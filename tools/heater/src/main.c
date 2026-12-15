/*****************************************************************************
 *
 * Copyright (c) 2025 Sven Kreiensen
 * All rights reserved.
 *
 * You can use this software under the terms of the MIT license
 * (see LICENSE.md).
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 *
 *****************************************************************************/

/*
 * allsky360-heater: switches the dew heater ring on one output OUT1-OUT4 of
 * the I/O board (PCA9534 I2C GPIO expander, lines named "OUT1".."OUT4").
 *
 * The output of the PCA9534 drops to LOW as soon as the process holding the
 * GPIO line releases it or ends. This daemon therefore holds exactly the one
 * line of heater_output for its whole lifetime; the other outputs stay free
 * for other programs.
 *
 * Safety:
 *  - The heater is OFF when the daemon starts (line requested with value 0),
 *    and it never restores an earlier state. Crash, kill -9, restart or
 *    reboot: the line is released and the heater is off.
 *  - heater_max_on_minutes > 0 switches the heater off after that time
 *    (CLOCK_MONOTONIC, unaffected by NTP jumps of the wall clock).
 *  - Switching on is accepted at most every MIN_SWITCH_INTERVAL seconds;
 *    switching off always.
 *  - The written value is read back; on a mismatch or error the line is
 *    released (= off) and requested again later.
 *
 * Control: a Unix stream socket (default /run/allsky360-heater/heater.sock,
 * mode 0660). Only processes of the same user (or root) are served (peer
 * credentials). Protocol: one line "STATUS", "ON" or "OFF", the answer is one
 * JSON object, then the connection is closed. The web API (POST
 * /api/heater/on|off with the api-token) is the only regular client;
 * "allsky360-heater --command on|off|status" is the same from the shell.
 */

#include <errno.h>
#include <getopt.h>
#include <gpiod.h>
#include <json-c/json.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define DEFAULT_CONFIG "/home/allskyuser/config.ini"
#define DEFAULT_SOCKET "/run/allsky360-heater/heater.sock"
#define CONSUMER "allsky360-heater"
#define MIN_SWITCH_INTERVAL 2  /* s between a change and the next switch-on */
#define RETRY_INTERVAL 30      /* s between two attempts to get the line */
#define DEFAULT_MAX_ON_MINUTES 120
#define MAX_MAX_ON_MINUTES 1440

typedef struct {
  int output;         /* 1-4 = OUT1-OUT4, 0 = no heater */
  int max_on_minutes; /* 0 = no limit */
} heater_config_t;

typedef struct {
  char line_name[8];
  struct gpiod_line *line; /* NULL: output not available (see error) */
  int on;
  time_t since;          /* wall clock of the last change */
  double changed_mono;   /* monotonic time of the last change */
  double off_at_mono;    /* monotonic deadline of the max on time, 0 = none */
  char error[200];       /* why the output is not available */
} heater_t;

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) {
  (void)sig;
  g_stop = 1;
}

static double mono_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + ts.tv_nsec / 1e9;
}

/* ── config.ini ─────────────────────────────────────────────────────────── */

static char *trim(char *s) {
  while (*s == ' ' || *s == '\t')
    s++;
  size_t len = strlen(s);
  while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' ||
                     s[len - 1] == '\r' || s[len - 1] == '\n'))
    s[--len] = '\0';
  return s;
}

static void set_int(const char *key, const char *value, long min, long max,
                    int *target) {
  char *end = NULL;
  errno = 0;
  long v = strtol(value, &end, 10);
  if (end == value || *end != '\0' || errno != 0 || v < min || v > max) {
    fprintf(stderr,
            "WARNING: config.ini: invalid %s '%s' (allowed %ld..%ld), using %d\n",
            key, value, min, max, *target);
    return;
  }
  *target = (int)v;
}

static int load_config(const char *filename, heater_config_t *c) {
  c->output = 0;
  c->max_on_minutes = DEFAULT_MAX_ON_MINUTES;

  FILE *f = fopen(filename, "r");
  if (!f) {
    fprintf(stderr, "ERROR: cannot open %s: %s\n", filename, strerror(errno));
    return -1;
  }
  char buf[1024];
  while (fgets(buf, sizeof(buf), f)) {
    if (!strchr(buf, '\n') && !feof(f)) {
      int ch;
      while ((ch = fgetc(f)) != EOF && ch != '\n')
        ;
      continue; /* over-long line, not one of ours */
    }
    char *p = trim(buf);
    if (*p == '\0' || *p == '#')
      continue;
    char *eq = strchr(p, '=');
    if (!eq)
      continue;
    *eq = '\0';
    char *key = trim(p);
    char *value = trim(eq + 1);
    if (strcmp(key, "heater_output") == 0)
      set_int(key, value, 0, 4, &c->output);
    else if (strcmp(key, "heater_max_on_minutes") == 0)
      set_int(key, value, 0, MAX_MAX_ON_MINUTES, &c->max_on_minutes);
  }
  fclose(f);
  return 0;
}

/* ── GPIO ───────────────────────────────────────────────────────────────── */

/* Request the heater line as output with value 0 (off). Only this one line
 * is requested; the other outputs of the expander stay free. */
static int heater_acquire(heater_t *h) {
  errno = 0;
  struct gpiod_line *line = gpiod_line_find(h->line_name);
  if (!line) {
    snprintf(h->error, sizeof(h->error), "GPIO line %s not found%s%s",
             h->line_name, errno ? ": " : " (I/O board connected?)",
             errno ? strerror(errno) : "");
    return -1;
  }
  if (gpiod_line_is_used(line)) {
    const char *consumer = gpiod_line_consumer(line);
    snprintf(h->error, sizeof(h->error), "%s is in use by '%s'", h->line_name,
             consumer ? consumer : "another process");
    gpiod_line_close_chip(line);
    return -1;
  }
  if (gpiod_line_request_output(line, CONSUMER, 0) < 0) {
    snprintf(h->error, sizeof(h->error), "cannot request %s: %s",
             h->line_name, strerror(errno));
    gpiod_line_close_chip(line);
    return -1;
  }
  h->line = line;
  h->on = 0;
  h->since = time(NULL);
  h->changed_mono = mono_now();
  h->off_at_mono = 0;
  h->error[0] = '\0';
  fprintf(stderr, "%s (%s line %u) acquired, heater off\n", h->line_name,
          gpiod_chip_name(gpiod_line_get_chip(line)), gpiod_line_offset(line));
  return 0;
}

/* Release the line: the PCA9534 output drops to LOW, the heater is off */
static void heater_release(heater_t *h) {
  if (!h->line)
    return;
  gpiod_line_set_value(h->line, 0);
  gpiod_line_release(h->line);
  gpiod_line_close_chip(h->line);
  h->line = NULL;
  if (h->on) {
    h->on = 0;
    h->since = time(NULL);
  }
  h->off_at_mono = 0;
}

/* Set the output and read it back. Returns 0 on success. On an error the
 * line is released (heater off) and requested again by the main loop. */
static int heater_set(heater_t *h, int on, int max_on_minutes,
                      const char *reason) {
  if (!h->line)
    return -1;
  int rc = gpiod_line_set_value(h->line, on);
  int readback = rc == 0 ? gpiod_line_get_value(h->line) : -1;
  if (rc < 0 || readback != on) {
    snprintf(h->error, sizeof(h->error), "%s: switching %s failed (%s)",
             h->line_name, on ? "on" : "off",
             rc < 0 ? strerror(errno) : "read back a different value");
    fprintf(stderr, "ERROR: %s, releasing the line (heater off)\n", h->error);
    heater_release(h);
    return -1;
  }
  if (h->on != on) {
    h->on = on;
    h->since = time(NULL);
    h->changed_mono = mono_now();
    fprintf(stderr, "Heater %s (%s): %s\n", on ? "ON" : "OFF", h->line_name,
            reason);
  }
  h->off_at_mono =
      (on && max_on_minutes > 0) ? h->changed_mono + max_on_minutes * 60.0 : 0;
  return 0;
}

/* ── Socket protocol ───────────────────────────────────────────────────── */

static json_object *status_json(const heater_t *h, const heater_config_t *c) {
  json_object *j = json_object_new_object();
  json_object_object_add(j, "output", json_object_new_int(c->output));
  json_object_object_add(j, "line", json_object_new_string(h->line_name));
  json_object_object_add(j, "available", json_object_new_boolean(h->line != NULL));
  json_object_object_add(j, "state", json_object_new_string(
                                         !h->line ? "unavailable" : h->on ? "on" : "off"));
  json_object_object_add(j, "since", json_object_new_int64((int64_t)h->since));
  json_object_object_add(j, "max_on_minutes", json_object_new_int(c->max_on_minutes));
  if (h->on && h->off_at_mono > 0) {
    double left = h->off_at_mono - mono_now();
    json_object_object_add(j, "auto_off_at", json_object_new_int64(
                                                 (int64_t)time(NULL) + (int64_t)(left > 0 ? left : 0)));
  } else {
    json_object_object_add(j, "auto_off_at", NULL);
  }
  json_object_object_add(j, "error", h->error[0] ? json_object_new_string(h->error) : NULL);
  return j;
}

static void reply(int fd, json_object *j, int ok, const char *code,
                  const char *message) {
  json_object_object_add(j, "ok", json_object_new_boolean(ok));
  if (code) {
    json_object_object_add(j, "code", json_object_new_string(code));
    json_object_object_add(j, "message", json_object_new_string(message));
  }
  const char *s = json_object_to_json_string_ext(j, JSON_C_TO_STRING_PLAIN);
  size_t len = strlen(s), off = 0;
  while (off < len) {
    ssize_t n = send(fd, s + off, len - off, MSG_NOSIGNAL);
    if (n <= 0)
      break;
    off += (size_t)n;
  }
  send(fd, "\n", 1, MSG_NOSIGNAL);
  json_object_put(j);
}

static void handle_client(int srv, heater_t *h, const heater_config_t *c) {
  int fd = accept4(srv, NULL, NULL, SOCK_CLOEXEC);
  if (fd < 0)
    return;

  /* Only our own user (the web API runs as allskyuser too) and root */
  struct ucred cred;
  socklen_t clen = sizeof(cred);
  if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &clen) != 0 ||
      (cred.uid != getuid() && cred.uid != 0)) {
    close(fd);
    return;
  }

  /* A stuck client must not block the daemon (and the max on time) */
  struct timeval tv = {1, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  char cmd[16];
  size_t n = 0;
  while (n < sizeof(cmd) - 1) {
    ssize_t r = recv(fd, cmd + n, 1, 0);
    if (r <= 0 || cmd[n] == '\n')
      break;
    n++;
  }
  cmd[n] = '\0';
  if (n > 0 && cmd[n - 1] == '\r')
    cmd[--n] = '\0';

  if (strcmp(cmd, "STATUS") == 0) {
    reply(fd, status_json(h, c), 1, NULL, NULL);
  } else if (strcmp(cmd, "OFF") == 0) {
    /* Off is always allowed, without rate limit. Without the line we cannot
     * vouch for the output (another process may hold it switched on). */
    if (!h->line)
      reply(fd, status_json(h, c), 0, "unavailable", h->error);
    else if (heater_set(h, 0, c->max_on_minutes, "switched off (API)") == 0)
      reply(fd, status_json(h, c), 1, NULL, NULL);
    else
      reply(fd, status_json(h, c), 0, "gpio_error", h->error);
  } else if (strcmp(cmd, "ON") == 0) {
    if (!h->line) {
      reply(fd, status_json(h, c), 0, "unavailable", h->error);
    } else if (h->on) {
      reply(fd, status_json(h, c), 1, NULL, NULL); /* timer keeps running */
    } else if (mono_now() - h->changed_mono < MIN_SWITCH_INTERVAL) {
      reply(fd, status_json(h, c), 0, "too_fast",
            "switched just now, try again in a few seconds");
    } else if (heater_set(h, 1, c->max_on_minutes, "switched on (API)") == 0) {
      reply(fd, status_json(h, c), 1, NULL, NULL);
    } else {
      reply(fd, status_json(h, c), 0, "gpio_error", h->error);
    }
  } else {
    reply(fd, json_object_new_object(), 0, "bad_command",
          "commands: STATUS, ON, OFF");
  }
  close(fd);
}

static int open_server(const char *path) {
  struct sockaddr_un addr = {.sun_family = AF_UNIX};
  if (strlen(path) >= sizeof(addr.sun_path)) {
    fprintf(stderr, "ERROR: socket path too long: %s\n", path);
    return -1;
  }
  snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path);

  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    fprintf(stderr, "ERROR: socket: %s\n", strerror(errno));
    return -1;
  }
  /* A stale socket of an earlier run (crash): remove it, but only a socket */
  struct stat st;
  if (lstat(path, &st) == 0 && S_ISSOCK(st.st_mode))
    unlink(path);
  mode_t old = umask(0117); /* socket 0660 */
  int rc = bind(fd, (struct sockaddr *)&addr, sizeof(addr));
  umask(old);
  if (rc != 0 || listen(fd, 4) != 0) {
    fprintf(stderr, "ERROR: cannot listen on %s: %s\n", path, strerror(errno));
    close(fd);
    return -1;
  }
  return fd;
}

/* ── Client mode (--command) ───────────────────────────────────────────── */

static int run_command(const char *path, const char *command) {
  const char *cmd = strcasecmp(command, "on") == 0       ? "ON"
                    : strcasecmp(command, "off") == 0    ? "OFF"
                    : strcasecmp(command, "status") == 0 ? "STATUS"
                                                         : NULL;
  if (!cmd) {
    fprintf(stderr, "ERROR: --command must be on, off or status\n");
    return 1;
  }
  struct sockaddr_un addr = {.sun_family = AF_UNIX};
  snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path);
  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0 || connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
    fprintf(stderr, "ERROR: cannot connect to %s: %s (allsky360-heater.service running?)\n",
            path, strerror(errno));
    if (fd >= 0)
      close(fd);
    return 2;
  }
  dprintf(fd, "%s\n", cmd);
  char buf[1024];
  ssize_t n, total = 0;
  while ((n = read(fd, buf, sizeof(buf))) > 0) {
    fwrite(buf, 1, (size_t)n, stdout);
    total += n;
  }
  close(fd);
  return total > 0 ? 0 : 2;
}

static void usage(const char *prog) {
  printf("Usage: %s [options]\n"
         "Holds the dew heater output (heater_output = OUT1-OUT4 of the I/O board)\n"
         "and switches it on request of the web API. The heater is off at start.\n\n"
         "  -c, --config FILE      config.ini (default %s)\n"
         "  -s, --socket PATH      control socket (default %s)\n"
         "  -C, --command CMD      client: send on, off or status to the running\n"
         "                         daemon and print its JSON answer\n"
         "  -h, --help             this help\n",
         prog, DEFAULT_CONFIG, DEFAULT_SOCKET);
}

int main(int argc, char **argv) {
  const char *config_file = DEFAULT_CONFIG;
  const char *socket_path = DEFAULT_SOCKET;
  const char *command = NULL;

  static const struct option opts[] = {{"config", required_argument, 0, 'c'},
                                       {"socket", required_argument, 0, 's'},
                                       {"command", required_argument, 0, 'C'},
                                       {"help", no_argument, 0, 'h'},
                                       {0, 0, 0, 0}};
  int opt;
  while ((opt = getopt_long(argc, argv, "c:s:C:h", opts, NULL)) != -1) {
    switch (opt) {
    case 'c': config_file = optarg; break;
    case 's': socket_path = optarg; break;
    case 'C': command = optarg; break;
    case 'h': usage(argv[0]); return 0;
    default: usage(argv[0]); return 1;
    }
  }
  setvbuf(stdout, NULL, _IOLBF, 0);
  setvbuf(stderr, NULL, _IOLBF, 0);

  if (command)
    return run_command(socket_path, command);

  heater_config_t cfg;
  if (load_config(config_file, &cfg) != 0)
    return 1;
  if (cfg.output == 0) {
    fprintf(stderr, "heater_output=0: no heater configured, nothing to do\n");
    return 0;
  }

  struct sigaction sa = {0};
  sa.sa_handler = on_signal; /* no SA_RESTART: poll() returns with EINTR */
  sigemptyset(&sa.sa_mask);
  sigaction(SIGTERM, &sa, NULL);
  sigaction(SIGINT, &sa, NULL);
  sigaction(SIGHUP, &sa, NULL);
  signal(SIGPIPE, SIG_IGN);

  heater_t h = {0};
  snprintf(h.line_name, sizeof(h.line_name), "OUT%d", cfg.output);
  h.since = time(NULL);
  h.changed_mono = mono_now();

  int srv = open_server(socket_path);
  if (srv < 0)
    return 1;

  if (cfg.max_on_minutes > 0)
    fprintf(stderr, "Heater on %s, maximum on time %d min\n", h.line_name,
            cfg.max_on_minutes);
  else
    fprintf(stderr, "Heater on %s, no maximum on time\n", h.line_name);

  double next_retry = 0;
  while (!g_stop) {
    double now = mono_now();
    if (!h.line && now >= next_retry) {
      if (heater_acquire(&h) != 0) {
        fprintf(stderr, "WARNING: %s, trying again in %d s\n", h.error, RETRY_INTERVAL);
        next_retry = now + RETRY_INTERVAL;
      }
    }
    if (h.on && h.off_at_mono > 0 && now >= h.off_at_mono) {
      char reason[64];
      snprintf(reason, sizeof(reason), "maximum on time of %d min reached",
               cfg.max_on_minutes);
      heater_set(&h, 0, cfg.max_on_minutes, reason);
    }

    struct pollfd pfd = {.fd = srv, .events = POLLIN};
    int rc = poll(&pfd, 1, 1000);
    if (rc > 0 && (pfd.revents & POLLIN))
      handle_client(srv, &h, &cfg);
  }

  /* Shutdown: off, release the line, remove the socket */
  if (h.on)
    fprintf(stderr, "Heater OFF (%s): service stopping\n", h.line_name);
  heater_release(&h);
  close(srv);
  unlink(socket_path);
  fprintf(stderr, "allsky360-heater stopped, heater off\n");
  return 0;
}
