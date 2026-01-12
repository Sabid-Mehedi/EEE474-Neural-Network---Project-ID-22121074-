\# Unsupervised Learning Project: VAE for Hybrid Language Music Clustering



\## Course Information

EEE474 – Neural Networks  

Department of Electrical and Electronic Engineering  

BRAC University  



\## Student Information

\- Name: Mehedi Hassan  

\- Student ID: 22121074  

\- Section: 01  



---



\## Project Overview



This project investigates unsupervised and weakly supervised music clustering using Variational Autoencoders (VAEs) with progressively increasing model complexity. The main objective is to analyze how nonlinear representation learning, multi-modal feature fusion, and conditional supervision influence clustering performance and latent space organization in music data.



The project is divided into three tasks of increasing difficulty:



\- Easy Task: Audio-only clustering using a basic VAE trained on the MIR-1K dataset.

\- Medium Task: Multi-modal clustering using a Convolutional VAE (CNN-VAE) that jointly encodes audio spectrograms and lyrics from the JamendoLyrics dataset.

\- Hard Task: Genre-aware clustering using a Conditional VAE (CVAE) that incorporates genre labels during training.



The focus of this work is on representation quality, latent space structure, and clustering behavior rather than strict genre classification accuracy.



---



\## Folder Structure

NN Project/

│

├── Easy/

│ ├── src/

│ └── results/

│

├── Medium/

│ ├── src/

│ └── results/

│

├── Hard/

│ ├── src/

│ └── results/

│

├── README.md

├── requirements.txt

└── LICENSE



---



\## Datasets Used



Easy Task:

\- MIR-1K Dataset  

&nbsp; Contains short vocal music clips suitable for learning low-level audio representations.



Medium and Hard Tasks:

\- JamendoLyrics Dataset  

&nbsp; Provides aligned audio files, lyrics, and genre metadata, making it suitable for multi-modal and conditional learning.



Note: Datasets are not included in this repository due to size and licensing constraints. Users must download them separately from official sources.



---



\## Methods Summary



\- Audio Feature Extraction: MFCCs and Mel-spectrograms using Librosa  

\- Lyrics Representation: TF-IDF vectorization  

\- Models: VAE, CNN-VAE, Conditional VAE  

\- Clustering: K-Means, Agglomerative Clustering, DBSCAN  

\- Evaluation Metrics: Silhouette Score, Calinski–Harabasz Index, Davies–Bouldin Index, ARI, NMI, Purity  



---



\## Installation



1\. Create virtual environment:python -m venv venv



2\. Activate environment (Windows):venv\\Scripts\\activate



3\. Install dependencies:pip install -r requirements.txt





---



\## Running the Project



Navigate to each task folder and run the training scripts. Example for Easy task:





cd Easy/src

python train\_vae.py



---



\## Results



All clustering metrics, latent vectors, and visualizations are stored inside the `results/` folder of each task. Detailed analysis and interpretations are provided in the project report.



---



\## License



This project is licensed under the MIT License.  

See the LICENSE file for details.



---



\## Acknowledgment



This project was completed as part of the EEE474 Neural Networks course at BRAC University.





