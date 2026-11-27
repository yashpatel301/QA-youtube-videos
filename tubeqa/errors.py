class TubeQAError(Exception):
    """An error with a message that is safe to show in the UI."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status
