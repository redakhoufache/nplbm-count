 # DiscreteNPLBM  
   
Official code for the paper \*\*"Bayesian Nonparametric Latent Block Models for Count Data"\*\*, accepted at \*\*AAAI 2027\*\* (Montréal, Canada).  
   
Bayesian nonparametric latent block models for count data co-clustering: a Gamma–Poisson collapsed Gibbs sampler (G-P) and a CRT-augmented Negative Binomial sampler (CRT-NB). Both models infer the numbers of row and column clusters from the data.  
   
\## Installation  
   
\`\`\`bash  
cd DiscreteNPLBM  
python -m venv venv  
source venv/bin/activate  
pip install --upgrade pip setuptools wheel  
pip install -r requirements.txt  
python -m spacy download en_core_web_sm  
\`\`\`  
   
\## Datasets  
   
The two synthetic datasets are included under \`data/\`. The four real datasets (BBC News, Classic4, Reviews, Reuters) are publicly available and not shipped with this repository due to their size. Download them from their original sources and place the resulting count matrices under \`data/\`:  
   
\- \*\*BBC News\*\*: http://mlg.ucd.ie/datasets/bbc.html  
\- \*\*Classic4\*\*: available from standard text-mining collections  
\- \*\*Reviews\*\*: from the CLUTO toolkit (Karypis, 2002), used in the form provided by Hoseinipour et al. (2025)  
\- \*\*Reuters\*\*: Reuters-21578 collection  
   
The preprocessing pipeline (spaCy) is described in the paper's supplementary material. The spaCy model is only required for preprocessing the real text datasets.  
   
\## Usage  
   
\`\`\`python  
import numpy as np  
from utils.io_utils import load_dataset  
from utils.probabilistic_utils import get_nb_prior, get_poisson_prior  
from models.crt_nb_model import CRTNegativeBinomialNPLBM  
from models.gamma_poisson_model import GammaPoissonNPLBM  
   
X_pois, z_pois, w_pois = load_dataset("Synthetic_1000x600_Poisson")  
X_nb, z_nb, w_nb = load_dataset("Synthetic_1000x600_NB")  
   
\# G-P  
N, P = X_pois.shape  
gp = GammaPoissonNPLBM(  
    X_pois, alpha=1.0, beta=1.0,  
    init_row_partition=np.zeros(N, dtype=int),  
    init_col_partition=np.zeros(P, dtype=int),  
    prior=get_poisson_prior(X_pois), sample_concentration=False, use_row_offset=True)  
pois_history = gp.fit(n_iters=100, true_row_labels=z_pois, true_col_labels=w_pois)  
   
\# CRT-NB  
N, P = X_nb.shape  
nb = CRTNegativeBinomialNPLBM(  
    X_nb, m_aux=20, alpha=1.0, beta=1.0,  
    init_row_partition=np.zeros(N, dtype=int),  
    init_col_partition=np.zeros(P, dtype=int),  
    prior=get_nb_prior(X_nb), sample_concentration=False, use_row_offset=True)  
nb_history = nb.fit(n_iters=100, true_row_labels=z_nb, true_col_labels=w_nb)  
\`\`\`  
   
Both models are initialized from a single cluster (\`init_row_partition\` and \`init_col_partition\` set to all zeros) and infer the numbers of clusters during sampling.  
   
\## Citation  
   
If you use this code, please cite:  
   
\`\`\`bibtex  
@inproceedings{khoufache2027bayesian,  
  title     = {Bayesian Nonparametric Latent Block Models for Count Data},  
  author    = {Khoufache, Reda and Azzag, Hanane and Lebbah, Mustapha and Bouchaffra, Djamel},  
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},  
  year      = {2027}  
}  
\`\`\`  
   
\## Acknowledgments  
   
Experiments presented in this paper were carried out using Grid5000, one of the precursor infrastructures of the SLICES-FR testbed, operated by a scientific interest group including 14 major French academic institutes and Universities (see https://slices-fr.eu/).  
