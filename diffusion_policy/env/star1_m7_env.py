class Star1M7OfflineEnv:
    """Offline placeholder for STAR1-style evaluation when Isaac/STAR1 is unavailable."""

    def __init__(self, zarr_path):
        self.zarr_path = zarr_path
