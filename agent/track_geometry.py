"""Frame-local provisional lane geometry from visible track-rail perspective.

Fit a regular six-rail fan from four or more independently visible metal/colored
rail segments. Missing rails may be interpolated *within* observed ground depths.
Never hold geometry through an occlusion, treat a box as verified occupancy, or
infer lanes from screen thirds. This is a scene-dependent visual heuristic.
"""

import cv2
import numpy as np

from .geometry import Geometry


class TrackGeometry:
    def __init__(self, config=None):
        self.config = config or {}
        self.last_diagnostics = {}

    def _reject(self, reason, groups=0):
        self.last_diagnostics = {
            "accepted": False,
            "reason": reason,
            "material_rail_groups": groups,
        }
        geometry = Geometry()
        geometry.reason = "Automatic rail geometry unavailable: " + reason
        return geometry

    def estimate(self, image, frame_id=""):
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or not image.size
        ):
            return self._reject("Expected nonempty uint8 BGR original image")
        if not frame_id:
            return self._reject("Unique frame identity required")
        h, w = image.shape[:2]
        if h < 100 or w < 100:
            return self._reject("Image too small for rail geometry")
        reference_y = 0.70 * h
        edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 40, 100)
        edges[: int(0.42 * h)] = 0
        edges[int(0.95 * h) :] = 0
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, 45,
            minLineLength=round(0.17 * h), maxLineGap=round(0.025 * h),
        )
        candidates = []
        for x1, y1, x2, y2 in ([] if lines is None else lines.reshape(-1, 4)):
            span = abs(int(y2) - int(y1))
            if span < 0.17 * h or max(y1, y2) < 0.82 * h or min(y1, y2) > 0.75 * h:
                continue
            slope = (float(x2) - x1) / (float(y2) - y1)
            if abs(slope) > 1.35:
                continue
            projected = float(x1) + (reference_y - float(y1)) * slope
            if not 0.16 * w < projected < 0.84 * w:
                continue
            # Longitudinal metal rails are relatively neutral gray/blue; older
            # scene-specific rails are pink. Reject purple platform edges.
            top = max(min(y1, y2), 0.57 * h)
            bottom = min(max(y1, y2), 0.93 * h)
            ys = np.rint(np.linspace(top, bottom, 30)).astype(int)
            xs = np.rint(projected + (ys - reference_y) * slope).astype(int)
            inside = (xs >= 3) & (xs < w - 3)
            xs, ys = xs[inside], ys[inside]
            if len(xs) < 15:
                continue
            pixels = image[ys[:, None], xs[:, None] + np.arange(-2, 3)[None, :]]
            blue, green, red = np.moveaxis(pixels.astype(np.int16), 2, 0)
            neutral = (blue - green < 38) & (red - green < 28) & (green > 42)
            pink = (
                (red - green > 16) & (red - blue > 16)
                & (np.abs(blue - green) < 20) & (red > 115)
            )
            if max(float(neutral.mean()), float(pink.mean())) < 0.40:
                continue
            candidates.append(
                (projected, slope, float(min(y1, y2)), float(max(y1, y2)), span)
            )
        # Parallel Hough fragments / highlight edges are correlated and count as
        # one rail. Their quantity is not interpreted as detection confidence.
        groups = []
        for candidate in sorted(candidates):
            if groups:
                previous_x = float(np.median([segment[0] for segment in groups[-1]]))
                previous_slope = float(np.median([segment[1] for segment in groups[-1]]))
                if (
                    candidate[0] - previous_x <= 0.014 * w
                    and abs(candidate[1] - previous_slope) < 0.11
                ):
                    groups[-1].append(candidate)
                    continue
            groups.append([candidate])
        observed = []
        for group in groups:
            values = np.asarray(group)
            observed.append((
                float(np.median(values[:, 0])),
                float(np.median(values[:, 1])),
                float(np.min(values[:, 2])),
                float(np.max(values[:, 3])),
                float(np.max(values[:, 4])),
            ))
        if len(observed) < 4:
            return self._reject(
                f"Only {len(observed)} independently visible material-matched rail groups; need 4",
                len(observed),
            )
        best = None
        hypotheses = []
        # Search 6-rail lattice phases without assuming where the player stands.
        # Positions and line slopes must agree with the SAME perspective fan.
        for a_index, a in enumerate(observed):
            for b in observed[a_index + 1 :]:
                gap = b[0] - a[0]
                if gap <= 0:
                    continue
                convergence = (b[1] - a[1]) / gap
                if not 1 / (0.65 * h) < convergence < 1 / (0.25 * h):
                    continue
                for separation in range(1, 6):
                    step = gap / separation
                    if not 0.035 * w <= step <= 0.135 * w:
                        continue
                    slope_step = (b[1] - a[1]) / separation
                    for first_index in range(6 - separation):
                        x0 = a[0] - first_index * step
                        slope0 = a[1] - first_index * slope_step
                        if x0 < 0.10 * w or x0 + 5 * step > 0.90 * w:
                            continue
                        used = set()
                        matches = []
                        error = 0.0
                        for rail in range(6):
                            target_x = x0 + rail * step
                            target_slope = slope0 + rail * slope_step
                            nearest = None
                            for group_index, group in enumerate(observed):
                                if group_index in used:
                                    continue
                                dx = abs(group[0] - target_x) / max(8.0, 0.18 * step)
                                ds = abs(group[1] - target_slope) / 0.085
                                residual = dx * dx + ds * ds
                                if dx <= 1 and ds <= 1 and (
                                    nearest is None or residual < nearest[0]
                                ):
                                    nearest = (residual, group_index, group)
                            if nearest is not None:
                                residual, group_index, group = nearest
                                used.add(group_index)
                                matches.append((rail, group_index, group))
                                error += residual
                        if len(matches) < 4 or matches[-1][0] - matches[0][0] < 4:
                            continue
                        center = x0 + 2.5 * step
                        centeredness = abs(center - 0.50 * w) / (0.11 * w)
                        exterior = 0
                        for group_index, group in enumerate(observed):
                            if group_index in used:
                                continue
                            if (
                                abs(group[0] - (x0 - step)) < 0.25 * step
                                or abs(group[0] - (x0 + 6 * step)) < 0.25 * step
                            ):
                                exterior += 1
                        score = (
                            12 * len(matches) - 2 * error
                            + 0.7 * min(exterior, 2)
                            - 1.7 * max(0.0, centeredness - 0.25)
                            + 0.02 * sum(m[2][4] for m in matches) / h
                        )
                        hypothesis = (score, center, step, matches)
                        hypotheses.append(hypothesis)
                        if best is None or score > best[0]:
                            best = hypothesis
        if best is None:
            return self._reject("Visible rail groups fail six-rail perspective consistency", len(observed))
        score, center, step, matches = best
        # Multiple equally credible lateral phases must remain UNKNOWN.
        alternatives = []
        for hypothesis in hypotheses:
            if abs(hypothesis[1] - center) > 0.60 * step:
                alternatives.append(hypothesis)
        if alternatives and score - max(alt[0] for alt in alternatives) < 0.65:
            return self._reject("Ambiguous six-rail lattice phase", len(observed))
        shared_top = max(match[2][2] for match in matches) / h
        shared_bottom = min(match[2][3] for match in matches) / h
        if shared_bottom - shared_top < 0.12:
            return self._reject("Insufficient shared visible rail depth", len(observed))
        sample = np.asarray([(rail, group[0], group[1]) for rail, _, group in matches])
        pos_step, pos_origin = np.polyfit(sample[:, 0], sample[:, 1], 1)
        slope_step, slope_origin = np.polyfit(sample[:, 0], sample[:, 2], 1)
        rows = []
        for y in (shared_top, (shared_top + shared_bottom) / 2, shared_bottom):
            projected = []
            for rail in range(6):
                x = pos_origin + pos_step * rail
                x += (slope_origin + slope_step * rail) * (y * h - reference_y)
                projected.append(x / w)
            if (
                min(projected) <= 0 or max(projected) >= 1
                or min(np.diff(projected)) <= 0.025
            ):
                return self._reject("Inferred rail fan leaves visible track bounds", len(observed))
            centers = []
            for lane in range(3):
                centers.append((projected[2 * lane] + projected[2 * lane + 1]) / 2)
            rows.append([float(y)] + centers)
        geometry = Geometry({
            "lane_rows": rows,
            "aspect_ratio": w / h,
            "automatic": True,
            "valid_frames": [str(frame_id).split("/")[-1]],
            "source_frame": str(frame_id),
            "provenance": {
                "method": "partial metal/colored rail lattice; 4+ visible rails and perspective gates",
                "scope": "current image only; interpolated rails are provisional, not measured",
            },
        })
        self.last_diagnostics = {
            "accepted": geometry.valid,
            "reason": geometry.reason,
            "material_rail_groups": len(observed),
            "matched_rails": len(matches),
            "lane_rows": rows,
        }
        return geometry


class TrackedLaneGeometry:
    """Short-lived provisional transport, supported by current ground pixels.

    A successful rail estimate is the only age-renewing source. Optical flow
    cannot turn an old rail calibration into fresh measured ground evidence.
    Callers must exclude every observed obstacle and player box in original pixels.
    """

    def __init__(self, config=None):
        self.estimator = TrackGeometry(config)
        self.reset()

    def reset(self):
        self.previous = None
        self.last_diagnostics = {}

    @staticmethod
    def _ground_mask(shape, boxes, scale, size):
        mask = np.zeros((size[1], size[0]), np.uint8)
        mask[round(.55 * size[1]):round(.95 * size[1])] = 255
        for box in boxes:
            x1, y1, x2, y2 = np.asarray(box, dtype=float) * scale
            if not np.isfinite([x1, y1, x2, y2]).all():
                raise ValueError("nonfinite exclusion")
            cv2.rectangle(mask, (round(x1) - 5, round(y1) - 5),
                          (round(x2) + 5, round(y2) + 5), 0, -1)
        return mask

    def estimate(self, image, timestamp, frame_id, exclude_boxes=()):
        fresh = self.estimator.estimate(image, frame_id)
        old = self.previous
        self.previous = None  # Any rejected transition breaks the chain.
        result = Geometry({**fresh.config, "provisional": True}) if fresh.valid else fresh
        try:
            timestamp = float(timestamp)
            if not np.isfinite(timestamp):
                raise ValueError("nonfinite timestamp")
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3:
                raise ValueError("invalid image")
            h, w = image.shape[:2]
            scale = min(1., 640 / w)
            size = (round(w * scale), round(h * scale))
            gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), size)
            mask = self._ground_mask(image.shape, tuple(exclude_boxes), scale, size)
            source_time = timestamp
            if not fresh.valid:
                if (old is None or old[0] != image.shape or not frame_id or frame_id == old[7]
                        or not 0 < timestamp - old[1] <= .25
                        or timestamp - old[2] > .5):
                    raise ValueError("No recent compatible rail source")
                _, _, source_time, previous_gray, previous_mask, geometry, _, _ = old
                points = cv2.goodFeaturesToTrack(previous_gray, 300, .02, 8, mask=previous_mask)
                if points is None or len(points) < 12:
                    raise ValueError("Insufficient unmasked ground features")
                moved, status, error = cv2.calcOpticalFlowPyrLK(previous_gray, gray, points, None)
                if moved is None:
                    raise ValueError("Ground flow unavailable")
                back, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, previous_gray, moved, None)
                if back is None:
                    raise ValueError("Backward ground flow unavailable")
                p, q = points[:, 0], moved[:, 0]
                pixels = np.rint(q).astype(int)
                inside = ((pixels[:, 0] >= 0) & (pixels[:, 0] < size[0])
                          & (pixels[:, 1] >= 0) & (pixels[:, 1] < size[1]))
                keep = (status.ravel() > 0) & (back_status.ravel() > 0) & inside
                keep &= np.linalg.norm(back[:, 0] - p, axis=1) <= 1.
                keep &= (error.ravel() < 25) & (np.linalg.norm(q - p, axis=1) < 80)
                keep[inside] &= mask[pixels[inside, 1], pixels[inside, 0]] > 0
                p, q = p[keep], q[keep]
                if len(p) < 12:
                    raise ValueError("Insufficient consistent current ground flow")
                matrix, inliers = cv2.findHomography(p, q, cv2.RANSAC, 1.5)
                if matrix is None or inliers is None or not np.isfinite(matrix).all():
                    raise ValueError("Invalid ground homography")
                accepted = inliers.ravel() > 0
                p, q = p[accepted], q[accepted]
                if len(p) < 12 or accepted.mean() < .65:
                    raise ValueError("Under-supported ground homography")
                for support in (p, q):
                    span = np.ptp(support, axis=0)
                    area = cv2.contourArea(cv2.convexHull(support))
                    if span[0] < .25 * size[0] or span[1] < .12 * size[1] or area < .025 * size[0] * size[1]:
                        raise ValueError("Ground inliers are not spatially spread")
                residual = cv2.perspectiveTransform(p[:, None], matrix)[:, 0] - q
                if np.quantile(np.linalg.norm(residual, axis=1), .95) > 1.5:
                    raise ValueError("Ground homography residual too high")
                # Reject folds, extreme scale and near-singular projective maps.
                if abs(matrix[2, 0]) * size[0] + abs(matrix[2, 1]) * size[1] > .25:
                    raise ValueError("Excessive ground perspective change")
                singular = np.linalg.svd(matrix[:2, :2], compute_uv=False)
                if np.linalg.det(matrix[:2, :2]) <= 0 or min(singular) < .7 or max(singular) > 1.4:
                    raise ValueError("Degenerate ground homography")
                endpoints = np.float32([[[row[lane] * size[0], row[0] * size[1]]
                                        for lane in (1, 2, 3)] for row in (geometry.rows[0], geometry.rows[-1])])
                projected = cv2.perspectiveTransform(endpoints.reshape(-1, 1, 2), matrix).reshape(2, 3, 2)
                top, bottom = projected[0], projected[1]
                low, high = max(top[:, 1]), min(bottom[:, 1])
                if not np.isfinite(projected).all() or high - low < .10 * size[1] or np.any(bottom[:, 1] <= top[:, 1]):
                    raise ValueError("Transported rail depth collapsed")
                rows = []
                for y in (low, (low + high) / 2, high):
                    xs = top[:, 0] + (bottom[:, 0] - top[:, 0]) * (y - top[:, 1]) / (bottom[:, 1] - top[:, 1])
                    if min(np.diff(xs)) < .04 * size[0]:
                        raise ValueError("Transported lanes overlap")
                    rows.append([float(y / size[1])] + (xs / size[0]).tolist())
                result = Geometry({"lane_rows": rows, "aspect_ratio": w / h,
                                   "automatic": True, "provisional": True,
                                   "source_frame": str(frame_id), "valid_frames": [str(frame_id).split("/")[-1]],
                                   "provenance": {"method": "current ground optical flow / RANSAC",
                                                  "scope": "current frame only; transported rail hypothesis"}})
            if result.valid:
                self.previous = (image.shape, timestamp, source_time, gray, mask, result, scale, frame_id)
            self.last_diagnostics = {"accepted": result.valid, "reason": result.reason,
                                     "propagated": result.valid and not fresh.valid}
            return result
        except (ValueError, TypeError, cv2.error, ZeroDivisionError) as exc:
            result = Geometry()
            result.reason = "Optical rail geometry unavailable: " + str(exc)
            self.last_diagnostics = {"accepted": False, "reason": result.reason, "propagated": False}
            return result
