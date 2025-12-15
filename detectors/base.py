# detectors/base.py
from abc import ABC, abstractmethod
from typing import List, Tuple
import numpy as np

# each detection: (x1,y1,x2,y2,score)
Detection = Tuple[int, int, int, int, float]

class BaseDetector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect objects in a frame and return list of detections."""
        raise NotImplementedError