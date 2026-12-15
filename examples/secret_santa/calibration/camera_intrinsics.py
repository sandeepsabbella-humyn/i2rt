"""The wrist camera's intrinsics (focal length, centre, lens distortion), from the ChArUco board, and the board itself.

    python runner.py print-board --output board.png                      # print at 100 %, then measure a square
    python runner.py calibrate-intrinsics --camera-source 0 --output wrist_camera_intrinsics.yml

Calibrate in the exact mode the camera will run in (resolution, lens mode such as a GoPro's Linear, zoom): any change
invalidates the result. With the camera still, move the board through the whole image, near and far and tilted up to
~45 degrees, corners included; a view is kept only when the board is somewhere new. ``--images DIR`` calibrates from
photos already taken instead. Aim for a reprojection error under 1 pixel.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, List, Optional, Tuple

import cv2
import numpy as np
import tyro
from perception.camera_model import CameraIntrinsics

from calibration.board import BoardConfig, BoardDetector, BoardView, LensModel
from calibration.solve import calibrate_intrinsics

MIN_CORNERS_FOR_INTRINSICS = 12
NEW_VIEW_MOVE_FRACTION = 0.08
"""A view is new if the board's centre moved this fraction of the image width from every kept view..."""
NEW_VIEW_SCALE_RATIO = 1.15
"""...or it looks this much bigger or smaller (nearer or farther), or tilted differently."""


@dataclass
class IntrinsicsArgs:
    camera_source: str = "0"
    frame_size: Tuple[int, int] = (1280, 720)
    """Width and height the frames are scaled to (stream sources only; a device gives its own size)."""
    images: Optional[Path] = None
    """Calibrate from these photos (*.png, *.jpg) instead of the camera."""
    view_count: int = 25
    lens_model: LensModel = "pinhole"
    """``fisheye`` for a fisheye lens (the Trinet wrist cameras): OpenCV's ``cv2.fisheye`` model, which the
    perception code reads from the calibration file."""
    save_views: Optional[Path] = None
    """Also save each kept frame here, to recalibrate later with --images."""
    board: BoardConfig = field(default_factory=BoardConfig)
    output: Path = Path("wrist_camera_intrinsics.yml")


@dataclass
class PrintBoardArgs:
    output: Path = Path("board.png")
    dots_per_inch: int = 300
    board: BoardConfig = field(default_factory=BoardConfig)


def _view_signature(view: BoardView, image_width: int) -> np.ndarray:
    """Where the board is (centre, as a fraction of the width), how big it looks, and how it is tilted."""
    centre = view.image_points.mean(axis=0) / image_width
    extent = view.image_points.max(axis=0) - view.image_points.min(axis=0)
    return np.array([*centre, np.log(np.linalg.norm(extent) + 1e-9), np.log((extent[0] + 1) / (extent[1] + 1))])


def is_new_view(view: BoardView, kept: List[np.ndarray], image_width: int) -> bool:
    signature = _view_signature(view, image_width)
    for other in kept:
        moved = np.linalg.norm(signature[:2] - other[:2])
        rescaled = abs(signature[2] - other[2])
        reshaped = abs(signature[3] - other[3])
        if moved < NEW_VIEW_MOVE_FRACTION and rescaled < np.log(NEW_VIEW_SCALE_RATIO) and reshaped < 0.15:
            return False
    return True


def _views_from_folder(folder: Path, detector: BoardDetector) -> Tuple[List[BoardView], Tuple[int, int]]:
    views, size = [], None
    paths = sorted([*folder.glob("*.png"), *folder.glob("*.jpg")])
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            continue
        image_size = (image.shape[1], image.shape[0])
        if size is not None and image_size != size:
            raise SystemExit(f"{path} is {image_size}, the others {size}: calibrate one camera mode at a time")
        size = image_size
        view = detector.find(image)
        if view is not None and len(view.object_points) >= MIN_CORNERS_FOR_INTRINSICS:
            views.append(view)
    if size is None:
        raise SystemExit(f"no images in {folder}")
    print(f"the board was found in {len(views)} of {len(paths)} images")
    return views, size


def _views_from_camera(args: IntrinsicsArgs, detector: BoardDetector) -> Tuple[List[BoardView], Tuple[int, int]]:
    from perception.person_trigger import CameraPersonTrigger

    source = int(args.camera_source) if args.camera_source.isdigit() else args.camera_source
    camera = CameraPersonTrigger(source, detector="hog", frame_size=args.frame_size)
    views: List[BoardView] = []
    signatures: List[np.ndarray] = []
    size = None
    if args.save_views is not None:
        args.save_views.mkdir(parents=True, exist_ok=True)
    print(f"move the board around the image; keeping {args.view_count} different views (Ctrl-C to stop early)")
    try:
        while len(views) < args.view_count:
            stamped = camera.next_stamped_frame()
            if stamped is None:
                continue
            image = stamped[0]
            size = (image.shape[1], image.shape[0])
            view = detector.find(image)
            if view is None or len(view.object_points) < MIN_CORNERS_FOR_INTRINSICS:
                continue
            if not is_new_view(view, signatures, size[0]):
                continue
            views.append(view)
            signatures.append(_view_signature(view, size[0]))
            if args.save_views is not None:
                cv2.imwrite(str(args.save_views / f"view_{len(views):02d}.png"), image)
            print(f"view {len(views)}/{args.view_count}: {len(view.object_points)} corners", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
    if size is None:
        raise SystemExit("no frame from the camera")
    return views, size


def run(args: Annotated[IntrinsicsArgs, tyro.conf.arg(name="")]) -> None:
    detector = BoardDetector(args.board)
    views, size = _views_from_folder(args.images, detector) if args.images else _views_from_camera(args, detector)
    try:
        intrinsics = calibrate_intrinsics(views, size, args.lens_model)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    CameraIntrinsics(
        image_width=size[0],
        image_height=size[1],
        camera_matrix=intrinsics.camera_matrix.tolist(),
        distortion=intrinsics.distortion.tolist(),
        lens_model=args.lens_model,
        reprojection_error_pixels=intrinsics.reprojection_error_pixels,
        view_count=len(views),
    ).save(args.output)
    verdict = "ok" if intrinsics.reprojection_error_pixels < 1.0 else "HIGH: retake, with the board flat and in focus"
    print(f"{len(views)} views, focal length {intrinsics.camera_matrix[0, 0]:.0f} px, reprojection error "
          f"{intrinsics.reprojection_error_pixels:.2f} px ({verdict}). Wrote {args.output}")  # fmt: skip


def print_board(args: Annotated[PrintBoardArgs, tyro.conf.arg(name="")]) -> None:
    pixels_per_metre = args.dots_per_inch / 0.0254
    margin = round(0.01 * pixels_per_metre)
    image = BoardDetector(args.board).board_image(pixels_per_metre, margin_pixels=margin)
    cv2.imwrite(str(args.output), image)
    width, height = args.board.size_metres
    print(f"wrote {args.output}: print at 100 % ({args.dots_per_inch} dpi), {width * 100:.0f} x {height * 100:.0f} cm "
          f"plus a 1 cm margin. Then measure a square: it must be {args.board.square_metres * 1000:.1f} mm, or pass "
          "--board.square-metres with what you measured.")  # fmt: skip
