"""Lazy Hugging Face Grounding DINO + SAM 2 segmentation backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .grounding import MaskProposal


# A smaller point-prompted mask replaces the best-scoring one only when its
# score is at least this fraction of the best.
POINT_MASK_SCORE_FRACTION = 0.85


@dataclass(frozen=True)
class HFGrounderConfig:
    detector_model: str | None = "IDEA-Research/grounding-dino-tiny"
    segmenter_model: str = "facebook/sam2.1-hiera-small"
    device: str = "cuda"
    box_threshold: float = 0.35
    text_threshold: float = 0.25


class HFGrounder:
    """Open-vocabulary boxes refined to masks, loaded only when constructed."""

    def __init__(self, config: HFGrounderConfig | None = None) -> None:
        self.config = config or HFGrounderConfig()
        try:
            import torch
            from PIL import Image
            from transformers import (
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
                Sam2Model,
                Sam2Processor,
            )
        except ImportError as exc:
            raise RuntimeError(
                "HFGrounder requires the 'rmbench-perception' extra "
                "(pip install 'robomem[rmbench-perception]'). Requested checkpoints: "
                f"{self.config.detector_model!r} and {self.config.segmenter_model!r}."
            ) from exc

        self._torch = torch
        self._image_type = Image
        try:
            self._detector_processor = None
            self._detector = None
            if self.config.detector_model:
                self._detector_processor = AutoProcessor.from_pretrained(
                    self.config.detector_model
                )
                self._detector = AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.config.detector_model
                ).to(self.config.device)
                self._detector.eval()
            self._segmenter_processor = Sam2Processor.from_pretrained(
                self.config.segmenter_model
            )
            self._segmenter = Sam2Model.from_pretrained(self.config.segmenter_model).to(
                self.config.device
            )
            self._segmenter.eval()
        except Exception as exc:
            raise RuntimeError(
                "Could not initialize rmbench-perception checkpoints "
                f"detector={self.config.detector_model!r}, "
                f"segmenter={self.config.segmenter_model!r}: {exc}"
            ) from exc

    @staticmethod
    def _move_inputs(inputs: Any, device: str) -> Any:
        return inputs.to(device) if hasattr(inputs, "to") else inputs

    @staticmethod
    def _requested_color(query: str) -> str | None:
        words = {
            token.strip(".,;:()[]{}-_\"")
            for token in str(query).lower().split()
        }
        aliases = {
            "grey": "gray",
        }
        for color in (
            "red",
            "green",
            "blue",
            "yellow",
            "orange",
            "purple",
            "white",
            "black",
            "gray",
            "grey",
        ):
            if color in words:
                return aliases.get(color, color)
        return None

    @staticmethod
    def _mask_matches_color(
        rgb: np.ndarray,
        mask: np.ndarray,
        color: str,
        *,
        minimum_fraction: float = 0.20,
    ) -> bool:
        pixels = np.asarray(rgb, dtype=float)[np.asarray(mask, dtype=bool)]
        if len(pixels) == 0:
            return False
        red, green, blue = pixels[:, 0], pixels[:, 1], pixels[:, 2]
        maximum = np.max(pixels, axis=1)
        minimum = np.min(pixels, axis=1)
        if color == "red":
            selected = (red >= 80.0) & (red >= 1.25 * green) & (red >= 1.25 * blue)
        elif color == "green":
            selected = (green >= 70.0) & (green >= 1.20 * red) & (green >= 1.20 * blue)
        elif color == "blue":
            selected = (blue >= 70.0) & (blue >= 1.20 * red) & (blue >= 1.20 * green)
        elif color == "yellow":
            selected = (red >= 100.0) & (green >= 100.0) & (blue <= 0.75 * np.minimum(red, green))
        elif color == "orange":
            selected = (red >= 100.0) & (red >= 1.20 * green) & (green >= 1.20 * blue)
        elif color == "purple":
            selected = (red >= 70.0) & (blue >= 70.0) & (green <= 0.80 * np.minimum(red, blue))
        elif color == "white":
            selected = (minimum >= 160.0) & ((maximum - minimum) <= 55.0)
        elif color == "black":
            selected = maximum <= 70.0
        else:  # gray
            selected = (
                (maximum >= 55.0)
                & (maximum <= 200.0)
                & ((maximum - minimum) <= 35.0)
            )
        return float(np.count_nonzero(selected)) / float(len(pixels)) >= minimum_fraction

    def _detect(self, query: str, image: Any) -> list[tuple[np.ndarray, float, str]]:
        torch = self._torch
        if self._detector is None or self._detector_processor is None:
            raise RuntimeError(
                "text-query grounding needs perception.detector_model; this grounder "
                "was built for point-prompted segmentation only"
            )
        inputs = self._detector_processor(
            images=image,
            text=[[query]],
            return_tensors="pt",
        )
        inputs = self._move_inputs(inputs, self.config.device)
        with torch.no_grad():
            outputs = self._detector(**inputs)
        postprocess_kwargs = {
            "threshold": self.config.box_threshold,
            "text_threshold": self.config.text_threshold,
            "target_sizes": [(image.height, image.width)],
        }
        input_ids = inputs.get("input_ids") if hasattr(inputs, "get") else None
        if input_ids is None:
            results = self._detector_processor.post_process_grounded_object_detection(
                outputs, **postprocess_kwargs
            )[0]
        else:
            results = self._detector_processor.post_process_grounded_object_detection(
                outputs, input_ids, **postprocess_kwargs
            )[0]
        labels = results.get("text_labels", results.get("labels", []))
        detections = []
        for box, score, label in zip(results["boxes"], results["scores"], labels):
            label_text = str(label)
            detections.append(
                (
                    np.asarray(box.detach().cpu(), dtype=float),
                    float(score.detach().cpu()),
                    label_text,
                )
            )
        return detections

    def _segment_box(self, image: Any, box_xyxy: np.ndarray) -> np.ndarray:
        torch = self._torch
        inputs = self._segmenter_processor(
            images=image,
            input_boxes=[[box_xyxy.tolist()]],
            return_tensors="pt",
        )
        inputs = self._move_inputs(inputs, self.config.device)
        with torch.no_grad():
            outputs = self._segmenter(**inputs, multimask_output=False)
        masks = self._segmenter_processor.post_process_masks(
            outputs.pred_masks.detach().cpu(), inputs["original_sizes"].detach().cpu()
        )[0]
        mask = np.asarray(masks.squeeze().detach().cpu())
        return mask > 0.0

    def _segment_box_point(
        self,
        image: Any,
        box_xyxy: np.ndarray,
        point_xy: np.ndarray,
    ) -> np.ndarray:
        torch = self._torch
        inputs = self._segmenter_processor(
            images=image,
            input_boxes=[[box_xyxy.tolist()]],
            input_points=[[[point_xy.tolist()]]],
            input_labels=[[[1]]],
            return_tensors="pt",
        )
        inputs = self._move_inputs(inputs, self.config.device)
        with torch.no_grad():
            outputs = self._segmenter(**inputs, multimask_output=False)
        masks = self._segmenter_processor.post_process_masks(
            outputs.pred_masks.detach().cpu(), inputs["original_sizes"].detach().cpu()
        )[0]
        mask = np.asarray(masks.squeeze().detach().cpu())
        return mask > 0.0

    def segment(self, query: str, rgb: np.ndarray) -> list[MaskProposal]:
        array = np.asarray(rgb, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("rgb must have shape (H, W, 3)")
        image = self._image_type.fromarray(array, mode="RGB")
        detections = list(self._detect(query, image))
        image_area = float(max(1, array.shape[0] * array.shape[1]))
        compact_labeled = []
        for detection in detections:
            box, _, label = detection
            x1, y1, x2, y2 = np.asarray(box, dtype=float)
            width = max(0.0, float(x2 - x1))
            height = max(0.0, float(y2 - y1))
            aspect = max(width, height) / max(min(width, height), 1.0)
            if (
                str(label).strip()
                and width * height <= 0.20 * image_area
                and aspect <= 3.0
            ):
                compact_labeled.append(detection)
        # Multiple compact decoded matches are strong instance evidence.  When
        # they are absent, retain unlabeled boxes: some noun phrases decode only
        # their composite boxes even though the individual detections are valid.
        if len(compact_labeled) >= 2:
            detections = compact_labeled
        proposals = []
        for box, confidence, label in detections:
            proposals.append(
                MaskProposal(
                    mask=self._segment_box(image, box),
                    confidence=confidence,
                    label=label,
                )
            )
        requested_color = self._requested_color(query)
        if requested_color is not None:
            color_consistent = [
                proposal
                for proposal in proposals
                if self._mask_matches_color(array, proposal.mask, requested_color)
            ]
            # Color words are useful evidence, not a hard dependency.  Retain
            # open-vocabulary fallbacks if lighting or texture leaves no
            # color-consistent proposal at all.
            if color_consistent:
                proposals = color_consistent
        return proposals

    def _point_candidates(self, image: Any, point_xy: np.ndarray) -> list[tuple[np.ndarray, float]]:
        torch = self._torch
        inputs = self._segmenter_processor(
            images=image,
            input_points=[[[point_xy.tolist()]]],
            input_labels=[[[1]]],
            return_tensors="pt",
        )
        inputs = self._move_inputs(inputs, self.config.device)
        with torch.no_grad():
            outputs = self._segmenter(**inputs, multimask_output=True)
        masks = self._segmenter_processor.post_process_masks(
            outputs.pred_masks.detach().cpu(), inputs["original_sizes"].detach().cpu()
        )[0]
        candidates = np.asarray(masks.squeeze(0).detach().cpu()) > 0.0
        scores = np.asarray(outputs.iou_scores.detach().cpu()).reshape(-1)
        if candidates.ndim == 2:
            return [(candidates, float(scores[0]) if scores.size else 1.0)]
        return [(candidates[index], float(scores[index])) for index in range(candidates.shape[0])]

    def segment_point_candidates(
        self, rgb: np.ndarray, point_rc: tuple[int, int]
    ) -> list[MaskProposal]:
        """Every SAM2 granularity for one positive point, scores as confidence."""

        array = np.asarray(rgb, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("rgb must have shape (H, W, 3)")
        row, col = int(point_rc[0]), int(point_rc[1])
        if not (0 <= row < array.shape[0] and 0 <= col < array.shape[1]):
            raise ValueError("point_rc must be inside the image")
        image = self._image_type.fromarray(array, mode="RGB")
        return [
            MaskProposal(mask=mask, confidence=score, label="point-candidate")
            for mask, score in self._point_candidates(image, np.array([col, row], dtype=float))
        ]

    def _segment_point(self, image: Any, point_xy: np.ndarray) -> np.ndarray:
        torch = self._torch
        inputs = self._segmenter_processor(
            images=image,
            input_points=[[[point_xy.tolist()]]],
            input_labels=[[[1]]],
            return_tensors="pt",
        )
        inputs = self._move_inputs(inputs, self.config.device)
        with torch.no_grad():
            outputs = self._segmenter(**inputs, multimask_output=True)
        masks = self._segmenter_processor.post_process_masks(
            outputs.pred_masks.detach().cpu(), inputs["original_sizes"].detach().cpu()
        )[0]
        candidates = np.asarray(masks.squeeze(0).detach().cpu()) > 0.0
        scores = np.asarray(outputs.iou_scores.detach().cpu()).reshape(-1)
        if candidates.ndim == 2:
            return candidates
        # SAM2 returns three granularities for a lone point.  Prefer the
        # smallest mask that scores nearly as well as the best: a whole-table
        # mask also contains the point but is never the object the model
        # meant, while a part of the object (half a T-block at 0.57 against
        # the whole at 0.95) scores clearly below the object itself.
        order = sorted(
            range(candidates.shape[0]),
            key=lambda index: (int(np.count_nonzero(candidates[index])), -float(scores[index])),
        )
        best_score = float(scores.max()) if scores.size else 0.0
        for index in order:
            if float(scores[index]) >= POINT_MASK_SCORE_FRACTION * best_score:
                return candidates[index]
        return candidates[order[0]]

    def segment_point(self, rgb: np.ndarray, point_rc: tuple[int, int]) -> MaskProposal:
        """Run only SAM2 with one positive point prompt given as (row, col)."""

        array = np.asarray(rgb, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("rgb must have shape (H, W, 3)")
        row, col = int(point_rc[0]), int(point_rc[1])
        if not (0 <= row < array.shape[0] and 0 <= col < array.shape[1]):
            raise ValueError("point_rc must be inside the image")
        image = self._image_type.fromarray(array, mode="RGB")
        return MaskProposal(
            mask=self._segment_point(image, np.array([col, row], dtype=float)),
            confidence=1.0,
            label="point",
        )

    def segment_box(self, rgb: np.ndarray, box_xyxy: np.ndarray) -> MaskProposal:
        """Run only SAM2 for a caller-supplied local box; never run DINO."""

        array = np.asarray(rgb, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("rgb must have shape (H, W, 3)")
        box = np.asarray(box_xyxy, dtype=float)
        if box.shape != (4,) or not np.all(np.isfinite(box)):
            raise ValueError("box_xyxy must contain four finite values")
        image = self._image_type.fromarray(array, mode="RGB")
        return MaskProposal(
            mask=self._segment_box(image, box),
            confidence=1.0,
            label="local-box",
        )

    def segment_box_point(
        self,
        rgb: np.ndarray,
        box_xyxy: np.ndarray,
        point_xy: np.ndarray,
    ) -> MaskProposal:
        """Run SAM2 with a local box and projected positive point only."""

        array = np.asarray(rgb, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("rgb must have shape (H, W, 3)")
        box = np.asarray(box_xyxy, dtype=float)
        point = np.asarray(point_xy, dtype=float)
        if box.shape != (4,) or not np.all(np.isfinite(box)):
            raise ValueError("box_xyxy must contain four finite values")
        if point.shape != (2,) or not np.all(np.isfinite(point)):
            raise ValueError("point_xy must contain two finite values")
        image = self._image_type.fromarray(array, mode="RGB")
        return MaskProposal(
            mask=self._segment_box_point(image, box, point),
            confidence=1.0,
            label="local-box-point",
        )


__all__ = ["HFGrounder", "HFGrounderConfig"]
