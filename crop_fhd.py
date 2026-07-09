#!/usr/bin/env python3
"""8K 動画から FHD (1920x1080) 領域を座標指定でクロップする.

使い方 (2段階):
  1) フレームだけで位置確認
     uv run python crop_fhd.py preview --x 500 --y 1000 --camera-id worldporter

     出力:
       - results/crop_preview/overview.jpg
       - results/crop_preview/crop_fhd.jpg
       - results/crop_preview/crop_meta.json  (サイドカーと同スキーマ)

  2) 位置が決まったら動画作成
     uv run python crop_fhd.py export --x 500 --y 1000 --camera-id worldporter \\
         -o results/worldporter_fhd.mp4

     動画と同階層にサイドカーを書く:
       results/worldporter_fhd.crop.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

DEFAULT_INPUT = Path("worldporter.MOV")
DEFAULT_PREVIEW_DIR = Path("results/crop_preview")
DEFAULT_OUTPUT = Path("results/worldporter_fhd.mp4")
DEFAULT_CAMERA_ID = "worldporter"
CROP_W, CROP_H = 1920, 1080
OVERVIEW_MAX_W = 1920


def probe_video(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,duration,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    stream = json.loads(out)["streams"][0]
    w, h = int(stream["width"]), int(stream["height"])
    num, den = stream["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    duration = float(stream.get("duration") or 0.0)
    return {"width": w, "height": h, "fps": fps, "duration": duration}


def clamp_xy(x: int, y: int, src_w: int, src_h: int) -> tuple[int, int]:
    max_x = src_w - CROP_W
    max_y = src_h - CROP_H
    if max_x < 0 or max_y < 0:
        raise SystemExit(
            f"入力解像度 {src_w}x{src_h} が FHD ({CROP_W}x{CROP_H}) より小さいです"
        )
    cx = max(0, min(int(x), max_x))
    cy = max(0, min(int(y), max_y))
    if cx != x or cy != y:
        print(f"[warn] 座標をクランプ: ({x},{y}) -> ({cx},{cy})  (max=({max_x},{max_y}))")
    return cx, cy


def build_crop_meta(
    *,
    camera_id: str,
    source: Path,
    info: dict,
    x: int,
    y: int,
    output: str | None = None,
    frame: int | None = None,
    time_s: float | None = None,
) -> dict:
    """パイプラインが読むクロップメタ（サイドカーと同スキーマ）."""
    meta: dict = {
        "camera_id": camera_id,
        "source": {
            "path": str(source),
            "width": int(info["width"]),
            "height": int(info["height"]),
            "fps": float(info["fps"]),
        },
        "crop": {
            "x": int(x),
            "y": int(y),
            "width": CROP_W,
            "height": CROP_H,
        },
    }
    if output is not None:
        meta["output"] = output
    if frame is not None:
        meta["frame"] = frame
    if time_s is not None:
        meta["time"] = time_s
    return meta


def write_crop_meta(path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"[ok] {path}")


def sidecar_path_for_video(video: Path) -> Path:
    return video.with_suffix("").with_name(video.stem + ".crop.json")


def seek_args(frame: int | None, time_s: float | None, fps: float) -> list[str]:
    if time_s is not None:
        t = max(0.0, float(time_s))
    elif frame is not None:
        t = max(0, int(frame)) / fps
    else:
        t = 0.0
    return ["-ss", f"{t:.6f}"]


def extract_full_frame(
    path: Path, frame: int | None, time_s: float | None, fps: float
) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        *seek_args(frame, time_s, fps),
        "-i",
        str(path),
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit("フレーム抽出に失敗しました (ffmpeg/cv2.imdecode)")
    return img


def cmd_preview(args: argparse.Namespace) -> None:
    src = Path(args.input)
    if not src.exists():
        raise SystemExit(f"入力がありません: {src}")

    info = probe_video(src)
    x, y = clamp_xy(args.x, args.y, info["width"], info["height"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[preview] {src}  {info['width']}x{info['height']} @ {info['fps']:.3f}fps"
    )
    print(f"[preview] crop=({x},{y}) size={CROP_W}x{CROP_H}  camera_id={args.camera_id}")

    frame = extract_full_frame(src, args.frame, args.time, info["fps"])
    h, w = frame.shape[:2]
    if (w, h) != (info["width"], info["height"]):
        print(f"[warn] probe={info['width']}x{info['height']} frame={w}x{h}")

    crop = frame[y : y + CROP_H, x : x + CROP_W].copy()
    crop_path = out_dir / "crop_fhd.jpg"
    cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

    scale = min(1.0, OVERVIEW_MAX_W / float(w))
    ow, oh = int(round(w * scale)), int(round(h * scale))
    overview = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
    ox1, oy1 = int(round(x * scale)), int(round(y * scale))
    ox2, oy2 = int(round((x + CROP_W) * scale)), int(round((y + CROP_H) * scale))
    cv2.rectangle(overview, (ox1, oy1), (ox2, oy2), (0, 255, 0), 3)
    label = f"FHD crop x={x} y={y}"
    cv2.putText(
        overview,
        label,
        (ox1, max(24, oy1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    overview_path = out_dir / "overview.jpg"
    cv2.imwrite(str(overview_path), overview, [cv2.IMWRITE_JPEG_QUALITY, 90])

    meta = build_crop_meta(
        camera_id=args.camera_id,
        source=src,
        info=info,
        x=x,
        y=y,
        frame=args.frame,
        time_s=args.time,
    )
    write_crop_meta(out_dir / "crop_meta.json", meta)

    print(f"[ok] {overview_path}")
    print(f"[ok] {crop_path}")
    print(
        f"\n位置OKなら:\n"
        f"  uv run python crop_fhd.py export --x {x} --y {y} "
        f"--camera-id {args.camera_id} -i {src} --start 0 --duration 30"
    )


def resolve_time_range(
    start: float | None,
    duration: float | None,
    end: float | None,
    src_duration: float,
) -> tuple[float, float | None]:
    t0 = max(0.0, float(start or 0.0))
    if src_duration > 0 and t0 >= src_duration:
        raise SystemExit(f"--start {t0} が動画長 {src_duration:.3f}s 以上です")

    if duration is not None and end is not None:
        raise SystemExit("--duration と --end は同時に指定できません")

    if duration is not None:
        if duration <= 0:
            raise SystemExit("--duration は正の数である必要があります")
        length: float | None = float(duration)
    elif end is not None:
        if end <= t0:
            raise SystemExit(f"--end ({end}) は --start ({t0}) より大きい必要があります")
        length = float(end) - t0
    else:
        length = None

    if length is not None and src_duration > 0:
        remain = src_duration - t0
        if length > remain:
            print(
                f"[warn] 指定長 {length:.3f}s が残り {remain:.3f}s を超えるため切り詰めます"
            )
            length = remain

    return t0, length


def cmd_export(args: argparse.Namespace) -> None:
    src = Path(args.input)
    if not src.exists():
        raise SystemExit(f"入力がありません: {src}")

    info = probe_video(src)
    x, y = clamp_xy(args.x, args.y, info["width"], info["height"])
    t0, length = resolve_time_range(
        args.start, args.duration, args.end, info["duration"]
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    vf = f"crop={CROP_W}:{CROP_H}:{x}:{y}"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-ss",
        f"{t0:.6f}",
        "-i",
        str(src),
    ]
    if length is not None:
        cmd += ["-t", f"{length:.6f}"]
    cmd += [
        "-vf",
        vf,
        "-c:v",
        args.vcodec,
        "-preset",
        args.preset,
        "-crf",
        str(args.crf),
        "-pix_fmt",
        "yuv420p",
    ]
    if args.keep_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    cmd.append(str(out))

    length_s = f"{length:.3f}s" if length is not None else "end"
    print(f"[export] {src} -> {out}")
    print(
        f"[export] crop=({x},{y}) {CROP_W}x{CROP_H}  "
        f"range={t0:.3f}s..{length_s}  vcodec={args.vcodec}  "
        f"camera_id={args.camera_id}"
    )
    print(" ".join(cmd))
    subprocess.check_call(cmd)
    print(f"[ok] {out}")

    meta = build_crop_meta(
        camera_id=args.camera_id,
        source=src,
        info=info,
        x=x,
        y=y,
        output=str(out),
    )
    write_crop_meta(sidecar_path_for_video(out), meta)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="8K動画から FHD 領域を座標クロップ (preview → export)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-i", "--input", type=Path, default=DEFAULT_INPUT)
    common.add_argument(
        "-x",
        "--x",
        dest="x",
        type=int,
        required=True,
        help="クロップ左上 X (px)",
    )
    common.add_argument(
        "-y",
        "--y",
        dest="y",
        type=int,
        required=True,
        help="クロップ左上 Y (px)",
    )
    common.add_argument(
        "--camera-id",
        default=DEFAULT_CAMERA_ID,
        help="MQTT / map_config と揃える camera_id (place 名)",
    )

    prev = sub.add_parser("preview", parents=[common], help="1フレームで位置確認")
    prev.add_argument("--frame", type=int, default=None, help="確認するフレーム番号")
    prev.add_argument("--time", type=float, default=None, help="確認する時刻 (秒)")
    prev.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_PREVIEW_DIR,
        help="preview 出力ディレクトリ",
    )
    prev.set_defaults(func=cmd_preview)

    exp = sub.add_parser("export", parents=[common], help="FHD クロップ動画を作成")
    exp.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    exp.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="開始時刻 (秒, デフォルト 0)",
    )
    exp.add_argument(
        "--duration",
        "-d",
        type=float,
        default=None,
        help="出力する長さ (秒). 未指定なら末尾まで",
    )
    exp.add_argument(
        "--end",
        type=float,
        default=None,
        help="終了時刻 (秒). --duration と排他",
    )
    exp.add_argument(
        "--vcodec",
        default="libx264",
        help="映像コーデック (libx264 / hevc_nvenc 等)",
    )
    exp.add_argument("--preset", default="fast")
    exp.add_argument("--crf", type=int, default=18)
    exp.add_argument(
        "--keep-audio",
        action="store_true",
        help="音声も残す (デフォルトは無音)",
    )
    exp.set_defaults(func=cmd_export)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
