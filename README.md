# LGL-VAE
## Latent Generative Landscape - Variational Autoencoder
### Ziegler, C., Martin, J., Sinner, C. and Morcos, F.  "Latent Generative Landscapes as Maps of Functional Diversity in Protein Sequence Space." Nature Communications, 14 (1), 2222, 2023
***
## **Instructions for Use**
- **Installation: Docker (Installation time less than 30 min if Docker already installed)**
    - [Download and install Docker here](https://docs.docker.com/get-docker/)
    - Clone/download this git repository to your system.
    - Navigate command line to unzipped directory and build the Docker image with this command:
        - ```docker build -f docker/Dockerfile -t lgl_vae .```
    - Then, run the image with this command:
        - ```docker run -p 5006:5006 -v <directory to save files to>:/docker lgl_vae```
    - Then, open http://localhost:5006 in your browser.
- **Using the interface to train a model**
    - Follow on screen instructions at the top of the initial web page to create an output folder, select an aligned fasta file, and train the model.
        - Training progress/LGL generation can be observed in the terminal.
    - When training has completed, load the model by selecting the file ```latent_generative_landscape.pkl``` in your model folder using the labeled File Select button, then hit "Plot LGL".
- **Visualizing sequences in the interface**
    - After training and loading a model, the "Plotting Tools" tab can be used to plot additional sequences and load sequence labels to quickly color the sequences by user defined labels.
    - Hit plot training data to plot the sequences used during training in the latent landscape. 
    - Under the Additional Sequences label, the "Plot Additional MSA as Gradient" button can be toggled to change the coloring of any additional sequences.
        - Plotting sequences as a gradient can be useful if you are plotting an evolutionary trajectory, with the fasta file containing the initial sequence at the top and the final sequence at the bottom (or vice versa).
        - Click the button to change the coloring to a solid color, useful for visualizing unordered groups of sequences.
    - **Additional sequences can be loaded** from a fasta file by selecting the browse button under the Additional Sequences label.
    - You can quickly label your sequences by functional attributes using the **CSV loading function**. 
        - Use the dropdown box to select which set of sequences you are labeling (Training or additional sequences).
        - Load the CSV for the selected sequence. CSV format is as follows:
            - First row is the Column label.
            - Subsequent rows are sequence labels. **You must have the same number of rows as sequences**, and they are applied to your sequences sequentially (first sequence in training MSA will correspond to the first non-column label row in your CSV).
        - Choose the CSV column, and the plot will update colors based on the labels you provided in that column.
    - **Using the lasso tool**, you can select encoded sequence points and their fasta header/sequences will be displayed in the lower right text box.
    - **The Legend Editing Tab** can be used to selectively remove sets of sequences that have a specific label from the main plot.
***
## **Troubleshooting**
- **I can't find the .pkl file to load the model!**
    - When setting the volume in Docker with ```-v <directory to save files to>:/docker```, try and use the full path to the LGL-VAE install directory.
- **Training the model and generating the landscape takes a very long time!**
    - Very long sequences or sequence sets with a large number of sequences in them will take substantially longer to process. To generate an LGL on more powerful hardware that cannot run a bokeh server, see additional scripts provided for training the model on another system without using the interface.
- **I get a Tensorflow error while training and it does not finish!**
    - Ensure all of the sequences in your training fasta are the same length.
- **Additional sequences I plot fail to show up and I get a crazy Tensorflow error!**
    -  All sequences must be the same length as the sequences you used to train the model with.
- **I picked a CSV column, but nothing happend and it gave me a pandas error like "N cannot be fit into M"!**
    - Whichever sequence file you select, the CSV you load must have the same number of rows as there are sequences + the additional row for the Columnn Headers.
- **I'm on an M1 Mac and the docker container is giving me errors like unsupported architecture or "can't find the right Tensorflow version"!**
    - The Dockerfile must be modified for this to work on ARM architectures, we are currently working on it. 
 
All other issues, please feel free to open a support ticket and we will help you out!
    
***
## **Demo (~30 min)**
- **Use fasta file to train network**
- **Use csv to relabel training sequences**
- **Can test additional sequences tool using original training fasta and csv**

***
## **Reproduction**
- **Use training and plotting files from Dryad (doi:10.5061/dryad.51c59zwbn)**

## Manual workflow: steps 14–16

For step 14, provide a reference sequence and an initial identity threshold:

```text
python manual_run.py --step 14 --model-out trained_vae_manual --sequence 0 --similarity-threshold 80
```

The resulting HTML map has a 0–100% slider. Moving it updates which sequences
are highlighted relative to the selected sequence; the selected sequence stays
red, similar sequences are cyan, and the remaining sequences are blue.

Run step 15 to compare sequence reconstruction with the DCA landscape:

```text
python manual_run.py --step 15 --model-out trained_vae_manual --dca-pkl trained_vae_manual/latent_generative_landscape.pkl
```

Step 15 saves a short-named HTML file for the original DCA score
(`step15_original.html`) and one HTML file for each reconstruction pass:
`step15_pass_01.html`, `step15_pass_02.html`, and so on. Each pass file contains
three plots: reconstructed DCA score (orange), change from the original DCA
score (purple), and change from the immediately previous reconstruction
(purple). Pass 1 compares its third plot with the original sequence. Every
legend includes Pearson's correlation coefficient (`r`) for that panel;
undefined coefficients are labeled explicitly. DCA scores come from the nearest
point in the latent DCA landscape. For N passes, step 15 creates N + 1 short
HTML links: one original and one combined three-panel link per pass. The files
share a local `plotly.min.js` asset so they remain usable offline. By default,
step 15 performs one reconstruction, as before. Added sequences can be
highlighted in every original/pass graph by passing `added_sequences_names`
(one FASTA ID/header or a list). They are resolved by ID or full FASTA
description, drawn red with larger markers, and reported as
`is_added_sequence=true` in both CSV reports. In CLI use
`--added-sequence-names ID1 "full FASTA header"` with the step 15 command.

To repeat the reconstruction → encoding → DCA comparison cycle up to five times, use
`--reconstruction-iterations 5`. To stop earlier when outputs are stable, add
`--stop-reconstruction-when-stable`; stability is reached when either the
average identity to the previous input is at least 99% or no more than 1% of
sequences changed. Both limits are configurable, and the iteration count
remains the safety cap. With automatic stopping enabled and no explicit
iteration count, the safety cap is 10; without automatic stopping, the default
remains one pass:

```text
python manual_run.py --step 15 --model-out trained_vae_manual --reconstruction-iterations 10 --stop-reconstruction-when-stable --stability-identity-percent 99.5 --max-changed-sequences-percent 2
```

The final CSV report still describes the last reconstruction compared with the
original sequences. The separate HTML graphs show the original and every
reconstruction pass. A separate `dca_reconstruction_report_iterations.csv`
records sequence similarity and DCA changes for each sequence at every pass.
When calling `step_15_evaluate_dca_reconstruction` or `run_steps` from Python,
the same settings are available as `reconstruction_iterations`,
`stop_when_stable` (or `stop_reconstruction_when_stable` for `run_steps`),
`stability_identity_percent`, and `max_changed_sequences_percent`.

Step 16 breaks down the DCA Hamiltonian by residue position for one sequence
and its reconstruction:

```text
python manual_run.py --step 16 --model-out trained_vae_manual --dca-pkl trained_vae_manual/latent_generative_landscape.pkl --dca-model-out trained_dca_manual.pkl --sequence 0
```

`--sequence` accepts a zero-based sequence index or a FASTA ID/header. The
interactive heatmap and a per-position CSV are saved in the model directory.
Each pairwise DCA interaction is split equally between its two positions for
display, so the sum of all position scores equals the sequence's DCA
Hamiltonian. The Hamiltonian is a model score, not a direct measure of fitness.
