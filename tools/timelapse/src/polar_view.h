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
#ifndef POLAR_VIEW_H
#define POLAR_VIEW_H

#include <stdint.h>
#include <time.h>

/*
 * Polar view: the sky of an allsky image around the celestial pole. The pole
 * is the centre of the frame, the distance from it is the polar distance
 * (equidistant). The frame is fixed to the stars: from image to image the
 * horizon turns with the Earth's rotation, the stars stay in place. The first
 * image is upright (zenith straight below the pole).
 */
typedef struct {
  double latitude;  /* degrees, north positive */
  double zenith_x, zenith_y, radius, north_deg; /* geometry of the images */
  time_t reference; /* time of the upright image */
} polar_view_t;

/** Geometry from config.ini and the time of the first image; prints the error
 * and returns -1. */
int polar_view_init(polar_view_t *pv, const char *config_path,
                    const char *first_image);

/** Time of image-YYYYMMDDHHMMSS.jpg (UTC); 0 on success. */
int polar_view_image_time(const char *filename, time_t *out);

/**
 * Loads an image of src_w x src_h pixels and maps it to a width x height
 * frame that holds the whole sky visible from the station in the course of a
 * day. Black below the horizon.
 *
 * @return RGB buffer (3 bytes per pixel, allsky_safe_free) or NULL.
 */
uint8_t *polar_view_load(const polar_view_t *pv, const char *filename,
                         int width, int height, int src_w, int src_h);

#endif // POLAR_VIEW_H
