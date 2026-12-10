"""Map shared foreground identities to the labels expected by official MIDI."""
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.datasets.single_view import foreground_objects
from pipeline.runtime.io import _json_dump


def prepare_input(inputs, dest, max_objects):
    dest = Path(dest)
    dest.mkdir(parents=True)
    foreground = foreground_objects(inputs)
    matches = [dict(native_object_id=index, **obj)
               for index, obj in enumerate(foreground[:max_objects], start=1)]
    labels = np.zeros(inputs.instances[0].shape, dtype=np.uint8)
    for match in matches:
        labels[inputs.instances[0] == match["mask_id"]] = match["native_object_id"]
    Image.fromarray(inputs.rgb[0]).save(dest / "rgb.png")
    Image.fromarray(labels).save(dest / "instances.png")
    matching = dict(schema="midi_inputs_v1", instance_source="gt",
                    matches=matches, matched_count=len(matches),
                    omitted_visible_mask_ids=[obj["mask_id"] for obj in foreground[max_objects:]])
    _json_dump(dest / "matching.json", matching)
    return dest, matches
