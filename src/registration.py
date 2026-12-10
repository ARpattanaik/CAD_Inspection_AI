from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import numpy as np

from .preprocessing import enhanced_gray


@dataclass
class RegistrationResult:
    matrix: np.ndarray | None
    method: str
    match_count: int
    inlier_count: int
    inlier_ratio: float
    reprojection_error: float | None
    reliable: bool
    warning: str | None
    matches_image: np.ndarray | None
    # Template responses are retained as evidence for the exposed compact
    # components used by the fallback; scores are heuristic similarities.
    anchor_scores: dict[int, float] = field(default_factory=dict)


def _features(gray: np.ndarray):
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=3500), "SIFT"
    return cv2.AKAZE_create(), "AKAZE"


def _anchor_template_registration(
    cad: np.ndarray, real: np.ndarray, labels: np.ndarray | None
) -> RegistrationResult | None:
    """Register repeatable visible fasteners with bounded local template search.

    Feature descriptors can be very sparse between a clean CAD render and a
    photograph.  The indexed CAD mask supplies reliable *candidate* anchors:
    compact, visible component islands (typically the exposed hex fasteners).
    This fallback never searches the whole image: candidates are matched only
    near their image-space CAD location and need a geometrically consistent
    affine fit. It is deliberately unavailable for different image sizes.
    """
    if labels is None or cad.shape[:2] != real.shape[:2]:
        return None
    gray_cad, gray_real = enhanced_gray(cad), enhanced_gray(real)
    anchors: list[tuple[int, np.ndarray, tuple[int, int, int, int]]] = []
    for value in np.unique(labels):
        if value == 0:
            continue
        binary = (labels == value).astype(np.uint8)
        _, connected, stats, _ = cv2.connectedComponentsWithStats(binary)
        if len(stats) <= 1:
            continue
        # A label can have tiny renderer artefacts elsewhere; use its dominant
        # connected island, not the full-label bounding rectangle.
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[largest, cv2.CC_STAT_AREA])
        if area < 8_000 or area > 45_000:
            continue
        x, y, w, h = (int(v) for v in stats[largest, :4])
        # Fasteners are compact islands; broad/fragmented mask regions are not anchors.
        compactness = area / max(w * h, 1)
        if compactness >= .50 and 80 <= w <= 300 and 80 <= h <= 300:
            anchors.append((int(value), np.array([x + w / 2, y + h / 2], np.float32), (x, y, w, h)))
    if len(anchors) < 3:
        return None

    source, destination, scores, source_values = [], [], [], []
    all_scores: dict[int, float] = {}
    padding, search = 30, 200
    for value, center, (x, y, w, h) in anchors:
        tx0, ty0 = max(0, x-padding), max(0, y-padding)
        tx1, ty1 = min(gray_cad.shape[1], x+w+padding), min(gray_cad.shape[0], y+h+padding)
        template = gray_cad[ty0:ty1, tx0:tx1]
        sx0, sy0 = max(0, tx0-search), max(0, ty0-search)
        sx1, sy1 = min(gray_real.shape[1], tx1+search), min(gray_real.shape[0], ty1+search)
        search_image = gray_real[sy0:sy1, sx0:sx1]
        if search_image.shape[0] < template.shape[0] or search_image.shape[1] < template.shape[1]:
            continue
        response = cv2.matchTemplate(search_image, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(response)
        all_scores[value] = float(score)
        # Require observable visual agreement rather than treating CAD geometry as evidence.
        if score < .30:
            continue
        matched_top_left = np.array([sx0 + location[0], sy0 + location[1]], np.float32)
        matched_center = matched_top_left + np.array([template.shape[1] / 2, template.shape[0] / 2], np.float32)
        source.append(center); destination.append(matched_center); scores.append(float(score)); source_values.append(value)
    if len(source) < 3:
        return None
    src = np.float32(source).reshape(-1, 1, 2)
    dst = np.float32(destination).reshape(-1, 1, 2)
    affine, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=60.0, maxIters=3000)
    if affine is None or inliers is None:
        return None
    keep = inliers.ravel().astype(bool)
    count = int(keep.sum())
    if count < 3:
        return None
    predicted = cv2.transform(src[keep], affine)
    error = float(np.mean(np.linalg.norm(predicted[:, 0] - dst[keep, 0], axis=1)))
    determinant = float(np.linalg.det(affine[:, :2]))
    # Avoid a degenerate fit or an implausible scale; a 2-D affine is apt only
    # for this near-identical camera/viewpoint fallback.
    reliable = bool(.65 <= abs(determinant) <= 1.45 and error <= 35.0 and np.mean(np.array(scores)[keep]) >= .30)
    if not reliable:
        return None
    matrix = np.vstack([affine, [0., 0., 1.]]).astype(np.float64)
    # Visual diagnostics must show the anchors actually used by the fallback.
    match_image = np.hstack([cad.copy(), real.copy()])
    offset = cad.shape[1]
    for i, (a, b) in enumerate(zip(source, destination)):
        color = (55, 205, 80) if keep[i] else (40, 45, 235)
        pa, pb = tuple(np.int32(a)), tuple(np.int32(b))
        cv2.circle(match_image, pa, 12, color, 3)
        cv2.circle(match_image, (pb[0]+offset, pb[1]), 12, color, 3)
        cv2.line(match_image, pa, (pb[0]+offset, pb[1]), color, 2)
    return RegistrationResult(matrix, "CAD-mask anchor templates + affine RANSAC", len(source), count, count/len(source), error, True, "SIFT correspondence was rejected; compact mask-anchor template registration was validated instead.", match_image, all_scores)


def register_cad_to_real(cad: np.ndarray, real: np.ndarray, min_matches: int = 8, reference_labels: np.ndarray | None = None) -> RegistrationResult:
    """Estimate CAD→real homography; reject fragile transforms rather than hallucinate alignment."""
    det, method = _features(enhanced_gray(cad))
    kp1, des1 = det.detectAndCompute(enhanced_gray(cad), None)
    kp2, des2 = det.detectAndCompute(enhanced_gray(real), None)
    if des1 is None or des2 is None:
        fallback = _anchor_template_registration(cad, real, reference_labels)
        return fallback or RegistrationResult(None, method, 0, 0, 0., None, False, "No usable visual features", None)
    matcher = cv2.BFMatcher(cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good = [a for a, b in pairs if a.distance < 0.72 * b.distance]
    match_image = cv2.drawMatches(cad, kp1, real, kp2, good[:100], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    if len(good) < min_matches:
        fallback = _anchor_template_registration(cad, real, reference_labels)
        return fallback or RegistrationResult(None, method, len(good), 0, 0., None, False, "Too few ratio-test matches", match_image)
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    if matrix is None or inliers is None:
        fallback = _anchor_template_registration(cad, real, reference_labels)
        return fallback or RegistrationResult(None, method, len(good), 0, 0., None, False, "RANSAC could not estimate homography", match_image)
    keep = inliers.ravel().astype(bool)
    projected = cv2.perspectiveTransform(src[keep], matrix)
    err = float(np.mean(np.linalg.norm(projected[:, 0] - dst[keep, 0], axis=1))) if np.any(keep) else None
    count = int(keep.sum()); ratio = count / len(good)
    # Perspective matrix must be finite and should map meaningful area into frame.
    h, w = cad.shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[[0,0],[w,0],[w,h],[0,h]]]), matrix)[0]
    poly_area = abs(cv2.contourArea(corners.astype(np.float32)))
    reliable = bool(ratio >= .18 and count >= min_matches and err is not None and err <= 10 and poly_area > .015 * real.shape[0] * real.shape[1] and np.all(np.isfinite(matrix)))
    warning = None if reliable else "Registration rejected: weak inliers, high error, or implausible projected extent"
    if not reliable:
        fallback = _anchor_template_registration(cad, real, reference_labels)
        if fallback is not None:
            return fallback
    return RegistrationResult(matrix if reliable else None, method, len(good), count, ratio, err, reliable, warning, match_image)


def warp_mask(mask: np.ndarray, matrix: np.ndarray, real_shape: tuple[int, int]) -> np.ndarray:
    return cv2.warpPerspective(mask, matrix, (real_shape[1], real_shape[0]), flags=cv2.INTER_NEAREST)
