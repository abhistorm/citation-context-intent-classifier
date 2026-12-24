"""Citation context intent classification (synthetic-data research prototype)."""
from .data import LABELS, DOMAINS, HELDOUT_DOMAINS, generate_dataset, CitationExample
from .features import FeatureExtractor
from .model import SoftmaxRegression
__all__=["LABELS","DOMAINS","HELDOUT_DOMAINS","generate_dataset","CitationExample","FeatureExtractor","SoftmaxRegression"]
__version__="1.0.0"
