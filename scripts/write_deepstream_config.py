#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from camera_ai.config import PROJECT_ROOT, get_camera_config


TEMPLATE = """\
[application]
enable-perf-measurement=1
perf-measurement-interval-sec=5

[tiled-display]
enable=1
rows=1
columns=1
width=1280
height=720
gpu-id=0
nvbuf-memory-type=0

[source0]
enable=1
type=4
uri={rtsp_url}
latency=200
gpu-id=0
cudadec-memtype=0

[sink0]
enable=1
type=1
sync=0
source-id=0
gpu-id=0
nvbuf-memory-type=0

[sink1]
enable=0
type=3
container=1
codec=1
enc-type=0
sync=0
bitrate=2000000
profile=0
output-file={output_file}
source-id=0

[sink2]
enable=0
type=4
codec=1
enc-type=0
sync=0
bitrate=4000000
profile=0
rtsp-port=8555
udp-port=5400

[osd]
enable=1
gpu-id=0
border-width=2
text-size=15
text-color=1;1;1;1;
text-bg-color=0.3;0.3;0.3;1
font=Serif
show-clock=0
nvbuf-memory-type=0

[streammux]
gpu-id=0
live-source=1
buffer-pool-size=4
batch-size=1
batched-push-timeout=40000
width=1280
height=720
enable-padding=1
nvbuf-memory-type=0

[primary-gie]
enable=1
gpu-id=0
model-engine-file=/opt/nvidia/deepstream/deepstream-7.1/samples/models/Primary_Detector/resnet18_trafficcamnet_pruned.onnx_b1_gpu0_int8.engine
batch-size=1
bbox-border-color0=1;0;0;1
bbox-border-color1=0;1;1;1
bbox-border-color2=0;0;1;1
bbox-border-color3=0;1;0;1
interval=0
gie-unique-id=1
nvbuf-memory-type=0
config-file={infer_config}

[tracker]
enable=1
tracker-width=640
tracker-height=384
ll-lib-file=/opt/nvidia/deepstream/deepstream-7.1/lib/libnvds_nvmultiobjecttracker.so
ll-config-file=/opt/nvidia/deepstream/deepstream-7.1/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml
gpu-id=0
display-tracking-id=1

[tests]
file-loop=0
"""


def main() -> int:
    cfg = get_camera_config()
    generated_dir = PROJECT_ROOT / "generated"
    generated_dir.mkdir(exist_ok=True)
    out = generated_dir / "deepstream_camera_app.txt"
    text = TEMPLATE.format(
        rtsp_url=cfg.rtsp_url,
        output_file=str(PROJECT_ROOT / "data" / "snapshots" / "deepstream-output.mp4"),
        infer_config=str(PROJECT_ROOT / "config" / "deepstream_infer_primary_camera.txt"),
    )
    out.write_text(text)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
