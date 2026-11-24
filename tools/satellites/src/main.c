/*****************************************************************************
 *
 * Copyright (c) 2026 Sven Kreiensen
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

// Downloads the orbital elements of one CelesTrak satellite group (default
// "visual": about 150 bright satellites) as OMM JSON and writes them to a
// file for the dashboard, which computes the positions in the browser
// (satellite.js, SGP4) for the station and the time of each image.
//
// The elements are the same for every station, so no location is needed
// here. OMM instead of TLE: the 5-digit catalogue numbers of the TLE format
// run out, newer objects are only published in the OMM formats.
//
// CelesTrak updates the data every 2 hours and blocks clients that download
// the same data more often. The timer runs every 2 hours; a download only
// happens when the file is older than satellite_update_interval hours (or
// belongs to another group). After a failure the old data stay in the file
// and the next timer run tries again, so there are never two downloads
// within 2 hours.
//
// Output file (always written when a download was tried):
//   "timestamp":  Unix time (UTC) of the data download (0 = never)
//   "checked":    Unix time of the last download attempt
//   "status":     "ok"                data downloaded
//                 "download_failed"   network / HTTP error, old data kept
//                 "rate_limited"      HTTP 403/429 from CelesTrak, old data kept
//                 "invalid_data"      response is not OMM JSON, old data kept
//   "error":      message of the last failure ("" with "ok")
//   "group":      CelesTrak group of the data
//   "count":      number of satellites
//   "satellites": the OMM records as CelesTrak delivers them
//
// Exit status: 0 ok (downloaded or still fresh), 2 download failed, the file
// keeps the old data (the systemd service counts this as success, the status
// page shows the age), 1 other errors (arguments, output file).

#include <ctype.h>
#include <curl/curl.h>
#include <errno.h>
#include <getopt.h>
#include <json-c/json.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define DEFAULT_GROUP "visual"
#define DEFAULT_UPDATE_INTERVAL_H 24
#define MIN_UPDATE_INTERVAL_H 2 /* CelesTrak's update cycle */
#define MAX_UPDATE_INTERVAL_H 168
#define CELESTRAK_URL "https://celestrak.org/NORAD/elements/gp.php?GROUP=%s&FORMAT=json"
#define MAX_RESPONSE_BYTES (64L * 1024 * 1024) /* "active" is about 25 MB */

static int debug = 0;

typedef struct {
  char group[32];
  int update_interval_h;
} sat_config_t;

/* ------------------------------------------------------------------ */
/* Configuration                                                       */
/* ------------------------------------------------------------------ */

/* CelesTrak group names: lower case letters, digits and '-' */
static int valid_group(const char *g) {
  size_t n = strlen(g);
  if (n == 0 || n > 31)
    return 0;
  for (size_t i = 0; i < n; i++)
    if (!(islower((unsigned char)g[i]) || isdigit((unsigned char)g[i]) || g[i] == '-'))
      return 0;
  return 1;
}

static void trim_right(char *s) {
  size_t n = strlen(s);
  while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r' || s[n - 1] == '\n'))
    s[--n] = '\0';
}

/* Reads satellite_group and satellite_update_interval; the other keys of
 * config.ini belong to the camera and the other tools */
static int load_config(const char *filename, sat_config_t *cfg) {
  FILE *f = fopen(filename, "r");
  if (!f) {
    fprintf(stderr, "ERROR: cannot open %s: %s\n", filename, strerror(errno));
    return 1;
  }

  char line[1024], key[64], value[512];
  while (fgets(line, sizeof(line), f)) {
    if (!strchr(line, '\n') && !feof(f)) {
      int c;
      while ((c = fgetc(f)) != EOF && c != '\n')
        ;
      continue;
    }
    if (line[0] == '#' || strlen(line) < 3)
      continue;
    trim_right(line);
    if (sscanf(line, "%63[^=] = \"%511[^\"]\"", key, value) != 2 &&
        sscanf(line, "%63[^=] = %511[^\n]", key, value) != 2)
      continue;
    trim_right(key);
    trim_right(value);

    if (strcmp(key, "satellite_group") == 0) {
      if (valid_group(value)) /* at most 31 characters */
        memcpy(cfg->group, value, strlen(value) + 1);
      else
        fprintf(stderr, "WARNING: %s: satellite_group '%s' is not a CelesTrak group name, using '%s'\n",
                filename, value, cfg->group);
    } else if (strcmp(key, "satellite_update_interval") == 0) {
      char *end;
      long h = strtol(value, &end, 10);
      if (end == value || *end != '\0')
        fprintf(stderr, "WARNING: %s: satellite_update_interval '%s' is not a number, using %d\n",
                filename, value, cfg->update_interval_h);
      else
        cfg->update_interval_h = h > INT32_MAX ? INT32_MAX : h < INT32_MIN ? INT32_MIN : (int)h;
    }
  }
  fclose(f);

  if (cfg->update_interval_h < MIN_UPDATE_INTERVAL_H || cfg->update_interval_h > MAX_UPDATE_INTERVAL_H) {
    int clamped = cfg->update_interval_h < MIN_UPDATE_INTERVAL_H ? MIN_UPDATE_INTERVAL_H : MAX_UPDATE_INTERVAL_H;
    fprintf(stderr, "WARNING: %s: satellite_update_interval %d is outside %d..%d hours, using %d\n",
            filename, cfg->update_interval_h, MIN_UPDATE_INTERVAL_H, MAX_UPDATE_INTERVAL_H, clamped);
    cfg->update_interval_h = clamped;
  }
  return 0;
}

/* ------------------------------------------------------------------ */
/* Download                                                            */
/* ------------------------------------------------------------------ */

struct mem_buffer {
  char *data;
  size_t size;
};

static size_t write_cb(void *ptr, size_t size, size_t nmemb, void *userdata) {
  size_t total = size * nmemb;
  struct mem_buffer *buf = userdata;
  if (buf->size + total > (size_t)MAX_RESPONSE_BYTES)
    return 0; /* aborts the transfer */
  char *tmp = realloc(buf->data, buf->size + total + 1);
  if (!tmp)
    return 0;
  buf->data = tmp;
  memcpy(buf->data + buf->size, ptr, total);
  buf->size += total;
  buf->data[buf->size] = '\0';
  return total;
}

/* Copies the start of a response into err for the log: one line, no
 * control characters */
static void excerpt(char *dst, size_t dstlen, const char *prefix, const char *body) {
  size_t n = (size_t)snprintf(dst, dstlen, "%s", prefix);
  for (const char *p = body; p && *p && n + 1 < dstlen && p - body < 120; p++)
    dst[n++] = (unsigned char)*p < 0x20 ? ' ' : *p;
  if (n < dstlen)
    dst[n] = '\0';
  trim_right(dst);
}

/* Returns the body (caller frees) or NULL; *http_code is 0 without a
 * response, err gets a message */
static char *download(const char *url, long *http_code, char *err, size_t errlen) {
  struct mem_buffer buf = {NULL, 0};
  char curl_err[CURL_ERROR_SIZE] = "";
  *http_code = 0;

  CURL *curl = curl_easy_init();
  if (!curl) {
    snprintf(err, errlen, "curl initialisation failed");
    return NULL;
  }
  curl_easy_setopt(curl, CURLOPT_URL, url);
  curl_easy_setopt(curl, CURLOPT_USERAGENT, "allsky360");
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 15L);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L);
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 3L);
  curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L);
  curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &buf);
  curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, curl_err);

  CURLcode rc = curl_easy_perform(curl);
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, http_code);
  curl_easy_cleanup(curl);

  if (rc != CURLE_OK) {
    snprintf(err, errlen, "%s", curl_err[0] ? curl_err : curl_easy_strerror(rc));
    trim_right(err);
    free(buf.data);
    return NULL;
  }
  /* file:// (tests) has no HTTP status */
  if (*http_code != 0 && *http_code != 200) {
    char prefix[32];
    snprintf(prefix, sizeof(prefix), "HTTP %ld%s", *http_code, buf.data ? ": " : "");
    excerpt(err, errlen, prefix, buf.data);
    free(buf.data);
    return NULL;
  }
  if (!buf.data || buf.size == 0) {
    snprintf(err, errlen, "empty response");
    free(buf.data);
    return NULL;
  }
  return buf.data;
}

/* ------------------------------------------------------------------ */
/* Validation                                                          */
/* ------------------------------------------------------------------ */

static int has_number(json_object *o, const char *key) {
  json_object *v;
  if (!json_object_object_get_ex(o, key, &v))
    return 0;
  json_type t = json_object_get_type(v);
  if (t != json_type_int && t != json_type_double)
    return 0;
  return isfinite(json_object_get_double(v));
}

static int has_string(json_object *o, const char *key) {
  json_object *v;
  return json_object_object_get_ex(o, key, &v) && json_object_is_type(v, json_type_string) &&
         json_object_get_string_len(v) > 0;
}

/* Everything satellite.js json2satrec() reads, and the name for the label */
static int valid_omm(json_object *o) {
  static const char *numbers[] = {"NORAD_CAT_ID", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION",
                                  "RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR",
                                  "MEAN_MOTION_DOT", "MEAN_MOTION_DDOT"};
  if (!json_object_is_type(o, json_type_object))
    return 0;
  if (!has_string(o, "OBJECT_NAME") || !has_string(o, "EPOCH"))
    return 0;
  for (size_t i = 0; i < sizeof(numbers) / sizeof(numbers[0]); i++)
    if (!has_number(o, numbers[i]))
      return 0;
  return 1;
}

/* Parses the response into an array of valid records; NULL if it is not a
 * JSON array or none is valid. CelesTrak answers some errors with plain text
 * ("GP data has not updated since your last successful download ...") */
static json_object *parse_omm(const char *body, int *skipped, char *err, size_t errlen) {
  *skipped = 0;
  json_object *root = json_tokener_parse(body);
  if (!root || !json_object_is_type(root, json_type_array)) {
    excerpt(err, errlen, "not a JSON array: ", body);
    json_object_put(root);
    return NULL;
  }
  json_object *out = json_object_new_array();
  size_t n = json_object_array_length(root);
  for (size_t i = 0; i < n; i++) {
    json_object *rec = json_object_array_get_idx(root, i);
    if (valid_omm(rec))
      json_object_array_add(out, json_object_get(rec));
    else
      (*skipped)++;
  }
  json_object_put(root);
  if (json_object_array_length(out) == 0) {
    snprintf(err, errlen, "no valid OMM records (%d skipped)", *skipped);
    json_object_put(out);
    return NULL;
  }
  return out;
}

/* ------------------------------------------------------------------ */
/* Output file                                                         */
/* ------------------------------------------------------------------ */

static int64_t get_int(json_object *o, const char *key, int64_t def) {
  json_object *v;
  return json_object_object_get_ex(o, key, &v) ? json_object_get_int64(v) : def;
}

static const char *get_string(json_object *o, const char *key) {
  json_object *v;
  return json_object_object_get_ex(o, key, &v) && json_object_is_type(v, json_type_string)
             ? json_object_get_string(v)
             : "";
}

/* Writes via a temporary file and rename(): the API never serves a half
 * written file */
static int write_output(const char *path, json_object *root) {
  char tmp[PATH_MAX];
  if (snprintf(tmp, sizeof(tmp), "%s.tmp", path) >= (int)sizeof(tmp)) {
    fprintf(stderr, "ERROR: output path too long: %s\n", path);
    return 1;
  }
  FILE *f = fopen(tmp, "w");
  if (!f) {
    fprintf(stderr, "ERROR: cannot write %s: %s\n", tmp, strerror(errno));
    return 1;
  }
  const char *s = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
  int ok = fputs(s, f) >= 0 && fputc('\n', f) != EOF;
  ok = (fclose(f) == 0) && ok;
  if (!ok || rename(tmp, path) != 0) {
    fprintf(stderr, "ERROR: cannot write %s: %s\n", path, strerror(errno));
    unlink(tmp);
    return 1;
  }
  return 0;
}

/* ------------------------------------------------------------------ */

static void print_help(const char *prog) {
  printf("Usage: %s -o <file> [OPTIONS]\n", prog);
  printf("Downloads the orbital elements (OMM JSON) of a CelesTrak satellite group.\n\n");
  printf("  -c, --config <file>  allsky360 config.ini (satellite_group,\n");
  printf("                       satellite_update_interval)\n");
  printf("  -o, --output <file>  output file, e.g. /opt/allsky360/allsky-api/public/satellites.json\n");
  printf("  -g, --group <name>   CelesTrak group (overrides the config, default %s)\n", DEFAULT_GROUP);
  printf("  -f, --force          download even if the data are fresh or the last\n");
  printf("                       attempt failed less than 2 hours ago\n");
  printf("                       (CelesTrak blocks repeated downloads within 2 hours)\n");
  printf("  -u, --url <url>      download from this URL instead (tests, e.g. file://)\n");
  printf("  -v, --debug          debug output\n");
  printf("  -h, --help           this help\n");
  printf("\nExit status: 0 ok, 2 download failed (old data kept), 1 other errors\n");
}

int main(int argc, char *argv[]) {
  static struct option long_options[] = {{"config", required_argument, 0, 'c'},
                                         {"output", required_argument, 0, 'o'},
                                         {"group", required_argument, 0, 'g'},
                                         {"force", no_argument, 0, 'f'},
                                         {"url", required_argument, 0, 'u'},
                                         {"debug", no_argument, 0, 'v'},
                                         {"help", no_argument, 0, 'h'},
                                         {0, 0, 0, 0}};
  sat_config_t cfg;
  snprintf(cfg.group, sizeof(cfg.group), "%s", DEFAULT_GROUP);
  cfg.update_interval_h = DEFAULT_UPDATE_INTERVAL_H;

  const char *config_path = NULL, *output = NULL, *group_arg = NULL, *url_arg = NULL;
  int force = 0, opt;
  while ((opt = getopt_long(argc, argv, "c:o:g:fu:vh", long_options, NULL)) != -1) {
    switch (opt) {
    case 'c': config_path = optarg; break;
    case 'o': output = optarg; break;
    case 'g': group_arg = optarg; break;
    case 'f': force = 1; break;
    case 'u': url_arg = optarg; break;
    case 'v': debug = 1; break;
    case 'h': print_help(argv[0]); return 0;
    default: print_help(argv[0]); return 1;
    }
  }
  if (!output) {
    print_help(argv[0]);
    return 1;
  }
  if (config_path && load_config(config_path, &cfg) != 0)
    return 1;
  if (group_arg) {
    if (!valid_group(group_arg)) {
      fprintf(stderr, "ERROR: '%s' is not a CelesTrak group name\n", group_arg);
      return 1;
    }
    snprintf(cfg.group, sizeof(cfg.group), "%s", group_arg);
  }

  time_t now = time(NULL);

  /* Previous file: its data are kept when the download fails */
  json_object *old = json_object_from_file(output);
  if (old && !json_object_is_type(old, json_type_object)) {
    json_object_put(old);
    old = NULL;
  }
  int same_group = old && strcmp(get_string(old, "group"), cfg.group) == 0;
  int64_t old_ts = same_group ? get_int(old, "timestamp", 0) : 0;
  int64_t last_check = same_group ? get_int(old, "checked", 0) : 0;
  json_object *old_sats = NULL;
  if (same_group && json_object_object_get_ex(old, "satellites", &old_sats) &&
      !json_object_is_type(old_sats, json_type_array))
    old_sats = NULL;

  if (!force && same_group) {
    /* Fresh data: nothing to do */
    int64_t age = now - old_ts;
    if (old_sats && old_ts > 0 && age >= 0 && age < (int64_t)cfg.update_interval_h * 3600) {
      if (debug)
        printf("%s: group %s is %.1f h old, next download after %d h\n", output, cfg.group,
               age / 3600.0, cfg.update_interval_h);
      json_object_put(old);
      return 0;
    }
    /* Failed attempt less than 2 hours ago: CelesTrak has no new data yet
     * and blocks repeated downloads. 5 minutes slack for the timer. */
    int64_t since = now - last_check;
    if (strcmp(get_string(old, "status"), "ok") != 0 && since >= 0 &&
        since < MIN_UPDATE_INTERVAL_H * 3600 - 300) {
      fprintf(stderr, "Last download failed %.0f min ago, waiting for the next run\n", since / 60.0);
      json_object_put(old);
      return 2;
    }
  }

  char url[512];
  if (url_arg)
    snprintf(url, sizeof(url), "%s", url_arg);
  else
    snprintf(url, sizeof(url), CELESTRAK_URL, cfg.group);
  if (debug)
    printf("Downloading %s\n", url);

  curl_global_init(CURL_GLOBAL_DEFAULT);
  char err[256] = "";
  long http_code = 0;
  char *body = download(url, &http_code, err, sizeof(err));
  curl_global_cleanup();

  const char *status = "ok";
  json_object *sats = NULL;
  int skipped = 0;
  if (!body)
    status = (http_code == 403 || http_code == 429) ? "rate_limited" : "download_failed";
  else {
    sats = parse_omm(body, &skipped, err, sizeof(err));
    free(body);
    if (!sats)
      status = "invalid_data";
  }

  json_object *root = json_object_new_object();
  if (sats) {
    json_object_object_add(root, "timestamp", json_object_new_int64(now));
  } else {
    fprintf(stderr, "Download of group %s failed: %s\n", cfg.group, err);
    /* Keep the previous data of the same group with their own timestamp */
    json_object_object_add(root, "timestamp", json_object_new_int64(old_sats ? old_ts : 0));
    sats = old_sats ? json_object_get(old_sats) : json_object_new_array();
  }
  json_object_object_add(root, "checked", json_object_new_int64(now));
  json_object_object_add(root, "status", json_object_new_string(status));
  json_object_object_add(root, "error", json_object_new_string(strcmp(status, "ok") ? err : ""));
  json_object_object_add(root, "group", json_object_new_string(cfg.group));
  json_object_object_add(root, "count", json_object_new_int((int)json_object_array_length(sats)));
  json_object_object_add(root, "satellites", sats);

  int rc = write_output(output, root);
  if (rc == 0 && strcmp(status, "ok") == 0)
    printf("Group %s: %zu satellites written to %s\n", cfg.group, json_object_array_length(sats), output);
  if (skipped)
    fprintf(stderr, "WARNING: %d invalid OMM records skipped\n", skipped);

  json_object_put(root);
  json_object_put(old);
  if (rc != 0)
    return 1;
  return strcmp(status, "ok") == 0 ? 0 : 2;
}
