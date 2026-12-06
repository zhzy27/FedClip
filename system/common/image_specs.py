"""Model-facing dimensions for the K1 low-rank CNN."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ImageSpec:
    num_classes: int
    input_size: int

    @property
    def image_shape(self):
        return (3, self.input_size, self.input_size)


IMAGE_SPECS = {
    'Cifar100': ImageSpec(100, 32),
    'Cifar10': ImageSpec(10, 32),
    'TinyImagenet': ImageSpec(200, 64),
}
