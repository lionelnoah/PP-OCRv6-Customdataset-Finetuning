# copyright (c) 2020 PaddlePaddle Authors. All Rights Reserve.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
This code is refer from:
https://github.com/WenmuZhou/DBNet.pytorch/blob/master/data_loader/modules/make_shrink_map.py
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import numpy as np
import cv2
from shapely.geometry import Polygon
import pyclipper

__all__ = ["MakeShrinkMap"]


class MakeShrinkMap(object):
    r"""
    Making binary mask from detection data with ICDAR format.
    Typically following the process of class `MakeICDARData`.
    """

    def __init__(self, min_text_size=8, shrink_ratio=0.4, **kwargs):
        self.min_text_size = min_text_size
        self.shrink_ratio = shrink_ratio
        if "total_epoch" in kwargs:
            self._base_shrink_ratio = shrink_ratio
            self._total_epoch = kwargs["total_epoch"]

    def __call__(self, data):
        image = data["image"]
        text_polys = data["polys"]
        ignore_tags = data["ignore_tags"]

        h, w = image.shape[:2]
        text_polys, ignore_tags = self.validate_polygons(text_polys, ignore_tags, h, w)
        gt = np.zeros((h, w), dtype=np.float32)
        mask = np.ones((h, w), dtype=np.float32)

        # Pass 1: Process "###" (ignore_tags[i] == True) regions FIRST so they never overwrite valid keys
        for i in range(len(text_polys)):
            if not ignore_tags[i]:
                continue
            polygon = text_polys[i]
            if np.isnan(polygon).any():
                continue
            height = max(polygon[:, 1]) - min(polygon[:, 1])
            width = max(polygon[:, 0]) - min(polygon[:, 0])
            cx = 0.5 * (max(polygon[:, 0]) + min(polygon[:, 0]))
            cy = 0.5 * (max(polygon[:, 1]) + min(polygon[:, 1]))
            poly_int = polygon.astype(np.int32)[np.newaxis, :, :]

            # 1) Top-right collapse arrow zone ('∨'/'✕' is labeled '###' in some images and valid in others)
            # 2) Small same-keycap superscripts (<36px, handled losslessly by spatial post-processing)
            if (cx > 0.80 * w and cy < 0.25 * h) or (height < 36 and width < 36):
                cv2.fillPoly(mask, poly_int, 0)
            else:
                # Hard-negative supervision on toolbar icons, candidate bars, and non-target buttons
                cv2.fillPoly(gt, poly_int, 0)
                cv2.fillPoly(mask, poly_int, 4.0)

        # Pass 2: Process valid target keys (ignore_tags[i] == False) SECOND so valid keys always take precedence
        for i in range(len(text_polys)):
            if ignore_tags[i]:
                continue
            polygon = text_polys[i]
            height = max(polygon[:, 1]) - min(polygon[:, 1])
            width = max(polygon[:, 0]) - min(polygon[:, 0])
            eff_min_size = 2 if (width / max(height, 1.0) >= 1.8 and width >= 8) else self.min_text_size
            if min(height, width) < eff_min_size:
                cv2.fillPoly(mask, polygon.astype(np.int32)[np.newaxis, :, :], 0)
                ignore_tags[i] = True
            else:
                if np.isnan(polygon).any():
                    ignore_tags[i] = True
                    continue
                # Clear any overlapping hard-negative mask from Pass 1 (e.g., spacebar mic overlapping '␣')
                cv2.fillPoly(mask, polygon.astype(np.int32)[np.newaxis, :, :], 1.0)
                polygon_shape = Polygon(polygon)
                subject = [tuple(l) for l in polygon]
                padding = pyclipper.PyclipperOffset()
                padding.AddPath(subject, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
                shrunk = []

                # Increase the shrink ratio every time we get multiple polygon returned back
                shrink_ratio = self.shrink_ratio
                if "epoch" in data and hasattr(self, "_base_shrink_ratio"):
                    shrink_ratio = self._base_shrink_ratio + 0.2 * data[
                        "epoch"
                    ] / float(self._total_epoch)
                min_side = min(height, width)
                max_side = max(height, width)
                is_flat = (width / max(height, 1.0) >= 1.8) or (height < 22)
                if is_flat:
                    shrink_ratio = max(shrink_ratio, 0.78)
                elif min_side < 18 or (max_side / max(min_side, 1.0) > 2.2 and min_side < 45):
                    shrink_ratio = max(shrink_ratio, 0.65)
                possible_ratios = np.arange(shrink_ratio, 1, shrink_ratio)
                np.append(possible_ratios, 1)
                for ratio in possible_ratios:
                    distance = (
                        polygon_shape.area
                        * (1 - np.power(ratio, 2))
                        / polygon_shape.length
                    )
                    shrunk = padding.Execute(-distance)
                    if len(shrunk) == 1:
                        break

                if is_flat:
                    need_rect_core = (shrunk == [])
                    if not need_rect_core:
                        sh_pts = np.array(shrunk[0]).reshape(-1, 2)
                        sh_h = sh_pts[:, 1].max() - sh_pts[:, 1].min()
                        if sh_h < 4.0:
                            need_rect_core = True
                    if need_rect_core:
                        x_min, x_max = float(np.min(polygon[:, 0])), float(np.max(polygon[:, 0]))
                        y_min, y_max = float(np.min(polygon[:, 1])), float(np.max(polygon[:, 1]))
                        cy_poly = 0.5 * (y_min + y_max)
                        core_h = max(4.0, min(height, max(4.0, 0.55 * height)))
                        pad_x = min(0.15 * width, max(0.0, 0.5 * (width - 4.0)))
                        rx0 = int(np.clip(round(x_min + pad_x), 0, w - 1))
                        rx1 = int(np.clip(round(x_max - pad_x), min(w - 1, rx0 + 2), w - 1))
                        ry0 = int(np.clip(round(cy_poly - 0.5 * core_h), 0, h - 1))
                        ry1 = int(np.clip(round(cy_poly + 0.5 * core_h), min(h - 1, ry0 + 4), h - 1))
                        rect_core = np.array([[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]], dtype=np.int32)
                        shrunk = [rect_core.tolist()]

                if shrunk == []:
                    cv2.fillPoly(mask, polygon.astype(np.int32)[np.newaxis, :, :], 0)
                    ignore_tags[i] = True
                    continue

                pos_weight = 2.5 if is_flat else 2.0
                for each_shrink in shrunk:
                    shrink = np.array(each_shrink).reshape(-1, 2)
                    cv2.fillPoly(gt, [shrink.astype(np.int32)], 1)
                    cv2.fillPoly(mask, [shrink.astype(np.int32)], pos_weight)

        data["shrink_map"] = gt
        data["shrink_mask"] = mask
        return data

    def validate_polygons(self, polygons, ignore_tags, h, w):
        """
        polygons (numpy.array, required): of shape (num_instances, num_points, 2)
        """
        if len(polygons) == 0:
            return polygons, ignore_tags
        assert len(polygons) == len(ignore_tags)
        for polygon in polygons:
            polygon[:, 0] = np.clip(polygon[:, 0], 0, w - 1)
            polygon[:, 1] = np.clip(polygon[:, 1], 0, h - 1)

        for i in range(len(polygons)):
            area = self.polygon_area(polygons[i])
            if abs(area) < 1:
                ignore_tags[i] = True
            if area > 0:
                polygons[i] = polygons[i][::-1, :]
        return polygons, ignore_tags

    def polygon_area(self, polygon):
        """
        compute polygon area
        """
        area = 0
        q = polygon[-1]
        for p in polygon:
            area += p[0] * q[1] - p[1] * q[0]
            q = p
        return area / 2.0
