"""Visual assets and inputs shared by reconstruction and Viser."""

from dataclasses import dataclass


@dataclass
class ReconInput:
    object_source_type: str
    object_source_uri: str
