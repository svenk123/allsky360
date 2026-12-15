/*****************************************************************************
 *
 * Copyright (c) 2025 Sven Kreiensen
 * All rights reserved.
 *
 * You can use this software under the terms of the MIT license
 * (see LICENSE.md).
 *
 * THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 *
 *****************************************************************************/
#include "allsky.h"
#define _GNU_SOURCE /* timegm */
#include "polar_view.h"
#include "../../common/image_set.h"
#include "allsky.h"
#include "image_loader.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#define DEG (M_PI / 180.0)
/* Rotation of the Earth relative to the stars, degrees per second */
#define SIDEREAL_RATE (360.98564736629 / 86400.0)
/* Samples per output pixel and axis, against aliasing (flickering stars) */
#define MAX_OVERSAMPLING 2

int polar_view_image_time(const char *filename, time_t *out) {
  const char *base = strrchr(filename, '/');
  base = base ? base + 1 : filename;
  char digits[15];
  struct tm tm;
  if (sscanf(base, "image-%14[0-9]", digits) != 1 || strlen(digits) != 14)
    return -1;
  memset(&tm, 0, sizeof(tm));
  if (sscanf(digits, "%4d%2d%2d%2d%2d%2d", &tm.tm_year, &tm.tm_mon, &tm.tm_mday,
             &tm.tm_hour, &tm.tm_min, &tm.tm_sec) != 6)
    return -1;
  tm.tm_year -= 1900;
  tm.tm_mon -= 1;
  *out = timegm(&tm);
  return 0;
}

int polar_view_init(polar_view_t *pv, const char *config_path,
                    const char *first_image) {
  tools_config_t cfg;
  tools_config_defaults(&cfg);
  if (tools_config_load(config_path, &cfg) != 0) {
    fprintf(stderr, "[ERROR] Cannot read %s.\n", config_path);
    return -1;
  }
  if (!cfg.have_latitude || fabs(cfg.latitude) > 90.0 || cfg.radius <= 0) {
    fprintf(stderr, "[ERROR] The polar view needs location_latitude and "
                    "image_horizon_radius in %s.\n", config_path);
    return -1;
  }
  pv->latitude = cfg.latitude;
  pv->zenith_x = cfg.zenith_x;
  pv->zenith_y = cfg.zenith_y;
  pv->radius = cfg.radius;
  pv->north_deg = cfg.north_deg;
  if (polar_view_image_time(first_image, &pv->reference) != 0) {
    fprintf(stderr, "[ERROR] The polar view needs file names "
                    "image-YYYYMMDDHHMMSS.jpg: %s\n", first_image);
    return -1;
  }
  return 0;
}

uint8_t *polar_view_load(const polar_view_t *pv, const char *filename,
                         int width, int height, int src_w, int src_h) {
  time_t ts;
  if (polar_view_image_time(filename, &ts) != 0)
    return NULL;
  uint8_t *src = load_and_resize_jpeg(filename, src_w, src_h, src_w, src_h);
  if (!src)
    return NULL;

  const int south = pv->latitude < 0;
  const float sin_lat = sin(pv->latitude * DEG);
  const float cos_lat = cos(pv->latitude * DEG);
  const float sin_rot = sin(pv->north_deg * DEG);
  const float cos_rot = cos(pv->north_deg * DEG);
  /* The hour angle of every star grows with the time */
  const double turn = difftime(ts, pv->reference) * SIDEREAL_RATE * DEG;
  const float sin_turn = sin(turn), cos_turn = cos(turn);

  /* The horizon opposite the pole is 180 degrees - |latitude| away from it:
   * this circle fills the frame */
  const float extent = (180.0 - fabs(pv->latitude)) * DEG;
  const float scale = (width < height ? width : height) / 2.0f / extent;
  const float src_scale = pv->radius / (M_PI / 2.0); /* pixels per radian */
  int n = (int)ceilf(src_scale / scale);
  n = n < 1 ? 1 : n > MAX_OVERSAMPLING ? MAX_OVERSAMPLING : n;

  uint8_t *out = allsky_safe_malloc((size_t)width * height * 3);

#pragma omp parallel for schedule(dynamic, 8)
  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      float sum[3] = {0, 0, 0};
      for (int s = 0; s < n * n; s++) {
        const float dx = x + (s % n + 0.5f) / n - width / 2.0f;
        const float dy = y + (s / n + 0.5f) / n - height / 2.0f;
        const float rho = sqrtf(dx * dx + dy * dy);
        const float theta = rho / scale; /* polar distance */
        if (theta > extent || rho < 1e-6f)
          continue;

        /* Hour angle in the upright image: 0 (meridian) below the pole; west
         * is right of the north pole and left of the south pole */
        const float sin_h0 = (south ? -dx : dx) / rho;
        const float cos_h0 = dy / rho;
        const float sin_h = sin_h0 * cos_turn + cos_h0 * sin_turn;
        const float cos_h = cos_h0 * cos_turn - sin_h0 * sin_turn;
        const float sin_dec = south ? -cosf(theta) : cosf(theta);
        const float cos_dec = sinf(theta);

        /* Direction as north/east/up */
        const float up = sin_dec * sin_lat + cos_dec * cos_h * cos_lat;
        if (up < 0.0f)
          continue;
        const float north = sin_dec * cos_lat - cos_dec * cos_h * sin_lat;
        const float east = -cos_dec * sin_h;

        /* Position in the allsky image (linear fisheye, east is left of
         * north), like azAltToImageXY() of the web interface */
        const float hor = sqrtf(north * north + east * east);
        const float r = src_scale * atan2f(hor, up);
        float sx = pv->zenith_x, sy = pv->zenith_y;
        if (hor > 1e-6f) {
          sx += r * (sin_rot * north - cos_rot * east) / hor;
          sy -= r * (cos_rot * north + sin_rot * east) / hor;
        }
        if (sx < 0.0f || sy < 0.0f || sx >= src_w - 1 || sy >= src_h - 1)
          continue;

        const int x0 = (int)sx, y0 = (int)sy;
        const float fx = sx - x0, fy = sy - y0;
        const uint8_t *p = &src[((size_t)y0 * src_w + x0) * 3];
        const uint8_t *q = p + (size_t)src_w * 3;
        for (int c = 0; c < 3; c++)
          sum[c] += (p[c] * (1 - fx) + p[c + 3] * fx) * (1 - fy) +
                    (q[c] * (1 - fx) + q[c + 3] * fx) * fy;
      }
      uint8_t *d = &out[((size_t)y * width + x) * 3];
      for (int c = 0; c < 3; c++)
        d[c] = (uint8_t)(sum[c] / (n * n) + 0.5f);
    }
  }

  allsky_safe_free(src);
  return out;
}
