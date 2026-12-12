from dataclasses import dataclass


@dataclass(frozen=True)
class LandmarkSpec:
    name: str
    points: int
    pupil_left: int
    pupil_right: int
    regions: dict[str, tuple[int, int]]


WFLW = LandmarkSpec(
    name="wflw",
    points=98,
    pupil_left=96,
    pupil_right=97,
    regions={
        "contorno": (0, 33),
        "cejas": (33, 51),
        "nariz": (51, 60),
        "ojos": (60, 76),
        "boca": (76, 96),
        "pupilas": (96, 98),
    },
)

W300 = LandmarkSpec(
    name="300w",
    points=68,
    pupil_left=36,
    pupil_right=45,
    regions={
        "mandibula": (0, 17),
        "cejas": (17, 27),
        "nariz": (27, 36),
        "ojos": (36, 48),
        "boca": (48, 68),
    },
)

SPECS = {"wflw": WFLW, "300w": W300}
