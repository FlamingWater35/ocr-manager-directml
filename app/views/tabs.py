"""`evidence_tabs(controller)`: the stage's four tabs (plan 3C, plus Video).

The factory `MainWindow` is built with. Each tab lives in its own module and
implements `StageTab`, and the stage shows the titles in this order.

The Video tab is the one tab that is not a detector's evidence: it is the
source itself, so a reviewer can watch the frames the other three describe.
The four share a `VideoLink`, which is how a click on a still in the Crop,
Brightness or Time ranges tab moves the player to that moment -- the tabs do
not know about each other, and `Stage` never lets one reach into another, so
the wire has to be built here, where all of them are made.
"""
from __future__ import annotations

from app.views.brightness_view import BrightnessTab
from app.views.crop_view import CropTab
from app.views.player import VideoLink
from app.views.ranges_view import RangesTab
from app.views.stage import StageTab
from app.views.video_view import VideoTab


def evidence_tabs(controller) -> list[StageTab]:
    link = VideoLink()
    return [
        CropTab(controller, link=link),
        BrightnessTab(controller, link=link),
        RangesTab(controller, link=link),
        VideoTab(controller, link=link),
    ]
