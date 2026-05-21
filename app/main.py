import sys
import os
import json
from datetime import datetime

sys.path.append(
    '/opt/nvidia/deepstream/deepstream/lib'
)

import gi
gi.require_version('Gst', '1.0')

from gi.repository import Gst

import pyds

from trajectory_engine import TrajectoryEngine
from collision_engine import CollisionEngine


# ======================================
# INIT
# ======================================

Gst.init(None)

trajectory_engine = TrajectoryEngine()

collision_engine = CollisionEngine()

# ======================================
# OUTPUT PATHS
# ======================================

VIDEO_PATH = \
    "/workspace/phase1b_metropolis/sample_videos/non_crash3.mp4"

OUTPUT_VIDEO = \
    "/workspace/phase1b_metropolis/outputs/videos/output.mp4"

LOG_FILE = \
    "/workspace/phase1b_metropolis/outputs/logs/collision_log.json"

SCREENSHOT_DIR = \
    "/workspace/phase1b_metropolis/outputs/screenshots"

os.makedirs(
    "/workspace/phase1b_metropolis/outputs/videos",
    exist_ok=True
)

os.makedirs(
    "/workspace/phase1b_metropolis/outputs/logs",
    exist_ok=True
)

os.makedirs(
    SCREENSHOT_DIR,
    exist_ok=True
)

# ======================================
# READABLE IDS
# ======================================

id_mapper = {}

next_readable_id = 1


def readable_id(raw_id):

    global next_readable_id

    if raw_id not in id_mapper:

        id_mapper[raw_id] = next_readable_id

        next_readable_id += 1

    return id_mapper[raw_id]


# ======================================
# PIPELINE
# ======================================

pipeline = Gst.Pipeline()

# ======================================
# SOURCE
# ======================================

source = Gst.ElementFactory.make(
    "filesrc",
    "file-source"
)

source.set_property(
    "location",
    VIDEO_PATH
)

decodebin = Gst.ElementFactory.make(
    "decodebin",
    "decoder"
)

# ======================================
# STREAMMUX
# ======================================

streammux = Gst.ElementFactory.make(
    "nvstreammux",
    "stream-muxer"
)

streammux.set_property(
    "width",
    1280
)

streammux.set_property(
    "height",
    720
)

streammux.set_property(
    "batch-size",
    1
)

streammux.set_property(
    "batched-push-timeout",
    4000000
)

# ======================================
# PRIMARY DETECTOR
# ======================================

pgie = Gst.ElementFactory.make(
    "nvinfer",
    "primary-inference"
)

pgie.set_property(
    "config-file-path",
    "/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_infer_primary.txt"
)

# ======================================
# TRACKER
# ======================================

tracker = Gst.ElementFactory.make(
    "nvtracker",
    "tracker"
)

tracker.set_property(
    "ll-lib-file",
    "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"
)

tracker.set_property(
    "ll-config-file",
    "/workspace/phase1b_metropolis/configs/tracker_config.yml"
)

tracker.set_property(
    "tracker-width",
    640
)

tracker.set_property(
    "tracker-height",
    384
)

# ======================================
# VIDEO CONVERTER
# ======================================

nvvidconv = Gst.ElementFactory.make(
    "nvvideoconvert",
    "convertor"
)

# ======================================
# OSD
# ======================================

nvosd = Gst.ElementFactory.make(
    "nvdsosd",
    "onscreendisplay"
)

# ======================================
# POST OSD CONVERTER
# ======================================

post_osd_convert = Gst.ElementFactory.make(
    "nvvideoconvert",
    "post-osd-convert"
)

# ======================================
# NVIDIA GPU ENCODER
# ======================================

encoder = Gst.ElementFactory.make(
    "nvv4l2h264enc",
    "encoder"
)

if not encoder:

    print(
        "Failed to create NVIDIA encoder"
    )

    sys.exit(1)

encoder.set_property(
    "bitrate",
    4000000
)

# ======================================
# PARSER
# ======================================

h264parse = Gst.ElementFactory.make(
    "h264parse",
    "h264-parser"
)

# ======================================
# MP4 MUXER
# ======================================

muxer = Gst.ElementFactory.make(
    "mp4mux",
    "muxer"
)

# ======================================
# FILE SINK
# ======================================

sink = Gst.ElementFactory.make(
    "filesink",
    "file-sink"
)

sink.set_property(
    "location",
    OUTPUT_VIDEO
)

sink.set_property(
    "sync",
    False
)

# ======================================
# ADD ELEMENTS
# ======================================

elements = [

    source,
    decodebin,
    streammux,
    pgie,
    tracker,
    nvvidconv,
    nvosd,
    post_osd_convert,
    encoder,
    h264parse,
    muxer,
    sink
]

for element in elements:

    if not element:

        print(
            "Failed creating element"
        )

        sys.exit(1)

    pipeline.add(element)

# ======================================
# LINKING
# ======================================

streammux.link(pgie)

pgie.link(tracker)

tracker.link(nvvidconv)

nvvidconv.link(nvosd)

nvosd.link(post_osd_convert)

post_osd_convert.link(encoder)

encoder.link(h264parse)

h264parse.link(muxer)

muxer.link(sink)

# ======================================
# DYNAMIC LINKING
# ======================================

def cb_newpad(
    decodebin,
    decoder_src_pad
):

    caps = decoder_src_pad.get_current_caps()

    gststruct = caps.get_structure(0)

    gstname = gststruct.get_name()

    print(
        f"New pad type: {gstname}"
    )

    if "video" in gstname:

        sink_pad = \
            streammux.request_pad_simple(
                "sink_0"
            )

        if not sink_pad.is_linked():

            decoder_src_pad.link(
                sink_pad
            )

            print(
                "Decoder linked "
                "to streammux"
            )


source.link(decodebin)

decodebin.connect(
    "pad-added",
    cb_newpad
)

# ======================================
# SAVE LOG
# ======================================

def save_collision_log(event):

    if not os.path.exists(LOG_FILE):

        with open(LOG_FILE, "w") as f:

            json.dump([], f)

    with open(LOG_FILE, "r") as f:

        data = json.load(f)

    data.append(event)

    with open(LOG_FILE, "w") as f:

        json.dump(
            data,
            f,
            indent=4
        )

# ======================================
# ANALYTICS PROBE
# ======================================

def analytics_probe(
    pad,
    info,
    u_data
):

    gst_buffer = info.get_buffer()

    if not gst_buffer:

        return Gst.PadProbeReturn.OK

    batch_meta = \
        pyds.gst_buffer_get_nvds_batch_meta(
            hash(gst_buffer)
        )

    l_frame = batch_meta.frame_meta_list

    while l_frame is not None:

        try:

            frame_meta = \
                pyds.NvDsFrameMeta.cast(
                    l_frame.data
                )

        except StopIteration:

            break

        frame_number = frame_meta.frame_num

        print(
            f"\n========== "
            f"FRAME {frame_number} "
            f"=========="
        )

        vehicles = []

        l_obj = frame_meta.obj_meta_list

        while l_obj is not None:

            try:

                obj_meta = \
                    pyds.NvDsObjectMeta.cast(
                        l_obj.data
                    )

            except StopIteration:

                break

            raw_id = obj_meta.object_id

            tracker_id = readable_id(
                raw_id
            )

            confidence = round(
                obj_meta.confidence,
                2
            )

            rect = obj_meta.rect_params

            left = int(rect.left)
            top = int(rect.top)
            width = int(rect.width)
            height = int(rect.height)

            bbox = (
                left,
                top,
                width,
                height
            )

            trajectory_engine.update(
                tracker_id,
                bbox
            )

            speed = \
                trajectory_engine.estimate_speed(
                    tracker_id
                )

            direction = \
                trajectory_engine.get_direction(
                    tracker_id
                )

            sudden_stop = \
                trajectory_engine.sudden_stop(
                    tracker_id
                )

            valid_motion = \
                trajectory_engine.is_valid_motion(
                    tracker_id
                )

            stability = \
                trajectory_engine.get_stability_score(
                    tracker_id
                )

            vehicle_data = {

                "id": tracker_id,

                "bbox": bbox,

                "speed": speed,

                "direction": direction,

                "sudden_stop": sudden_stop,

                "valid_motion": valid_motion
            }

            vehicles.append(
                vehicle_data
            )

            # ==================================
            # DISPLAY TEXT
            # ==================================

            txt = obj_meta.text_params

            txt.display_text = (

                f"ID:{tracker_id} "

                f"{direction} "

                f"S:{speed} "

                f"ST:{stability}"
            )

            print(

                f"ID:{tracker_id} | "

                f"Speed:{speed} | "

                f"Dir:{direction} | "

                f"Stop:{sudden_stop} | "

                f"Stable:{stability} | "

                f"Conf:{confidence}"
            )

            try:

                l_obj = l_obj.next

            except StopIteration:

                break

        # ==================================
        # COLLISION DETECTION
        # ==================================

        collisions = \
            collision_engine.detect_collisions(
                vehicles
            )

        for collision in collisions:

            print(
                f"\n🚨 COLLISION DETECTED: "
                f"{collision}"
            )

            collision["frame"] = frame_number

            collision["timestamp"] = \
                datetime.now().isoformat()

            save_collision_log(
                collision
            )

        try:

            l_frame = l_frame.next

        except StopIteration:

            break

    return Gst.PadProbeReturn.OK

# ======================================
# ATTACH PROBE
# ======================================

tracker_src_pad = \
    tracker.get_static_pad("src")

tracker_src_pad.add_probe(

    Gst.PadProbeType.BUFFER,

    analytics_probe,

    0
)

# ======================================
# START PIPELINE
# ======================================

print(
    "\n🚀 Starting NVIDIA "
    "Collision Analytics Pipeline...\n"
)

pipeline.set_state(
    Gst.State.PLAYING
)

bus = pipeline.get_bus()

try:

    while True:

        msg = bus.timed_pop_filtered(

            10000,

            Gst.MessageType.ERROR |

            Gst.MessageType.EOS
        )

        if msg:

            t = msg.type

            if t == Gst.MessageType.ERROR:

                err, debug = \
                    msg.parse_error()

                print(
                    "ERROR:",
                    err,
                    debug
                )

                break

            elif t == Gst.MessageType.EOS:

                print(
                    "\n✅ End Of Stream"
                )

                break

except KeyboardInterrupt:

    print(
        "\nInterrupted"
    )

# ======================================
# CLEANUP
# ======================================

pipeline.set_state(
    Gst.State.NULL
)

print(
    "\n✅ Pipeline Completed"
)

print(
    f"\n📹 Output Video Saved: "
    f"{OUTPUT_VIDEO}"
)

print(
    f"📝 Collision Logs Saved: "
    f"{LOG_FILE}"
)

print(
    f"📸 Screenshots Folder: "
    f"{SCREENSHOT_DIR}"
)