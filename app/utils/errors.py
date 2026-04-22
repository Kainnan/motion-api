class MotionAPIError(Exception):
    """Base error for the motion API."""

    status_code: int = 500

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class DownloadError(MotionAPIError):
    status_code = 502


class InvalidZipError(MotionAPIError):
    status_code = 400


class InvalidImageError(MotionAPIError):
    status_code = 400


class RenderError(MotionAPIError):
    status_code = 500


class UploadError(MotionAPIError):
    status_code = 502
