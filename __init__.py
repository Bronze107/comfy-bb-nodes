import os
import sys

from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

WEB_DIRECTORY = "./web"

# The directory name "comfy-bb-nodes" is not a valid Python module name, so the
# package cannot use relative imports. Expose the sibling modules via sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from text_nodes import LoadWildcardFile, NormalizeText, RandomFromList, WildcardReplace
from video_nodes import VideoInfo, ConcatVideos, ResampleFPS, SplitVideoByFrames
from minimax_nodes import MiniMaxH3Timeline
from image_nodes import ScaleImageToTotalPixelsCoverCrop, MaskedInpaintCrop, MaskedInpaintPaste, IPhone5Camera, RicohGR3HDF, CCTVBodycam, KodakC713, ApplyLut, ConvertWebpToPng
from bbox_nodes import DescribeBoundingBoxes, RandomBoundingBoxes, RandomBoundingBoxesAdvanced
from qwen_nodes import QwenImage21Sigmas, TextEncodeQwenImage21Latent
from model_nodes import MultiLoraLoader
from relight_nodes import BBRelight, BBRelightLight
from sampling_nodes import register_samplers

register_samplers()


class BBExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            LoadWildcardFile,
            RandomFromList,
            WildcardReplace,
            NormalizeText,
            VideoInfo,
            ConcatVideos,
            ResampleFPS,
            SplitVideoByFrames,
            ScaleImageToTotalPixelsCoverCrop,
            MaskedInpaintCrop,
            MaskedInpaintPaste,
            IPhone5Camera,
            RicohGR3HDF,
            CCTVBodycam,
            KodakC713,
            ApplyLut,
            ConvertWebpToPng,
            RandomBoundingBoxes,
            RandomBoundingBoxesAdvanced,
            DescribeBoundingBoxes,
            TextEncodeQwenImage21Latent,
            QwenImage21Sigmas,
            MultiLoraLoader,
            BBRelight,
            BBRelightLight,
            MiniMaxH3Timeline,
        ]


async def comfy_entrypoint() -> BBExtension:
    return BBExtension()
