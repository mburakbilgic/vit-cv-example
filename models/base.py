from abc import ABC, abstractmethod
from typing import List
import numpy as np



class BaseModelWrapper(ABC):
    @abstractmethod
    def load_checkpoint(self, path: str):
        raise NotImplementedError
    
    @abstractmethod
    def infer_batch(self, crops:List[np.ndarray]) -> List[float]:
        """Return a list of scores/probabilities aligned with crops"""
        raise NotImplementedError
