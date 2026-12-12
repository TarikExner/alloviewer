"""Define file limits, supported extensions and cleanup timing."""
MAX_THUMB_SIZE = 512
MAX_FILE_SIZE_MB = 100

IMAGE_EXTENSIONS = {
    ".tif",
    ".tiff",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
}

FCS_EXTENSIONS = {
    ".fcs",
}

LAYOUT_EXTENSIONS = {
    ".xlsx",
    ".xlsm",
}

CLEANUP_PERIOD_HOURS = 24.0
