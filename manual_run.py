"""Manual, step-by-step runner for learning the LGL-VAE project.

This file is intended as a study scaffold. It keeps the code split into
independent pieces so you can run and modify each part separately.

Examples:
    python manual_run.py --step 1
    python manual_run.py --step 2 3 4 5
    python manual_run.py --step 2,3,4,5
    python manual_run.py --step 8 --dca-model-out trained_dca_manual.pkl
    python manual_run.py --step 9 --model-out trained_vae_manual
    python manual_run.py --step 12 --dca-pkl trained_vae_manual/latent_generative_landscape.pkl
    python manual_run.py --step 9 --model-out trained_vae_manual --dca-model-out trained_dca_manual.pkl
    python manual_run.py --step 13 --model-out trained_vae_manual --dca-pkl trained_vae_manual/latent_generative_landscape.pkl
    python manual_run.py --step 14 --model-out trained_vae_manual --sequence 0 --similarity-threshold 80
    python manual_run.py --step 14 --model-out trained_vae_manual --sequence 0 --similarity-threshold 80 --three-dimensional
    python manual_run.py --step 15 --model-out trained_vae_manual --dca-pkl trained_vae_manual/latent_generative_landscape.pkl
    python manual_run.py --step 16 --model-out trained_vae_manual --dca-pkl trained_vae_manual/latent_generative_landscape.pkl --dca-model-out trained_dca_manual.pkl --sequence 0
    python manual_run.py --step all

Direct Python use:
    from manual_run import run_steps
    run_steps([2, 3, 4, 5], fasta_path="globin_demo/training_sequences.fasta")
"""

from __future__ import annotations

import argparse
import bz2
import base64
import csv
import io
import math
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from Bio import SeqIO

from model.generator import get_fasta_file_dimensions, read_fasta_as_one_hot_encoded, seq_code
from model.model import VAE

DEFAULT_FASTA = "globin_demo/training_sequences.fasta"


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def parse_steps(raw_steps: list[str]) -> list[int]:
    """Accepts values like ["1", "2,3", "4", "all"] and returns ints."""
    flat: list[int] = []
    for item in raw_steps:
        value = str(item).strip().lower()
        if value == "all":
            return list(range(1, 17))
        for part in value.split(","):
            cleaned = part.strip()
            if not cleaned:
                continue
            flat.append(int(cleaned))
    return flat


def step_2_inspect_fasta(path: str) -> None:
    """Step 2: basic FASTA info."""
    print_header("Krok 2: zkontroluj, kolik sekvencí a jak dlouhá je každá")
    num_sequences, seq_len = get_fasta_file_dimensions(path)
    print(f"Cesta: {path}")
    print(f"Počet sekvencí: {num_sequences}")
    print(f"Délka sekvence: {seq_len}")

    for i, record in enumerate(SeqIO.parse(path, "fasta")):
        if i >= 3:
            break
        print(f"Příklad sekvence {i}: header={record.id}, délka={len(record.seq)}")


def step_3_preview_sequences(path: str, limit: int = 2) -> None:
    """Step 2: look at raw FASTA records."""
    print_header("Krok 3: prohlédni si RAW data v FASTA formátu")
    for i, record in enumerate(SeqIO.parse(path, "fasta")):
        if i >= limit:
            break
        print(f"[{i}] header: {record.id}")
        print(f"    sekvence: {str(record.seq)[:80]}")


def step_4_encode_one_sequence(path: str, index: int = 0) -> None:
    """Step 3: convert one sequence to one-hot representation."""
    print_header("Krok 4: jedna sekvence -> one-hot matice")
    for i, encoded in enumerate(read_fasta_as_one_hot_encoded(path)):
        if i != index:
            continue
        print(f"Vybraná sekvence index: {i}")
        print(f"Shape po one-hot: {encoded.shape}")
        print(f"První 10 hodnot: {encoded[:10]}")
        print(f"Počet prvků: {encoded.size}")
        return

    raise ValueError(f"Sekvence s indexem {index} nebyla nalezena v souboru {path}")


def step_5_build_model(path: str) -> VAE:
    """Step 4: build model architecture without training yet."""
    print_header("Krok 5: sestav model, ale ještě ho netrainuj")
    _, seq_len = get_fasta_file_dimensions(path)
    print(f"Délka sekvence pro model: {seq_len}")
    model = VAE(
        num_aa_types=23,
        dim_latent_vars=2,
        dim_msa_vars=seq_len,
        num_hidden_units=seq_len * 3,
        activation_func="relu",
        regularization=1e-4,
    )
    model.compute_output_shape(input_shape=(None, 23 * seq_len))
    print("Model byl vytvořen.")
    print("Encoder summary:")
    model.encoder.summary()
    print("Decoder summary:")
    model.decoder.summary()
    return model


def step_6_make_dataset(path: str, batch_size: int = 4) -> tf.data.Dataset:
    """Optional helper step: build a TensorFlow dataset and inspect one batch."""
    print_header("Krok 6: volitelný helper - dataset")
    ds = tf.data.Dataset.from_generator(
        lambda: read_fasta_as_one_hot_encoded(path),
        tf.int8,
    )
    ds = ds.shuffle(100)
    ds = ds.batch(batch_size)

    for batch in ds.take(1):
        print(f"Shape batch: {batch.shape}")
        print(f"dtype: {batch.dtype}")
        print(f"První 3 řádky první sekvence: {batch[0, :3]}")

    return ds


def step_7_train_full_model(path: str, model_out: str = "trained_vae_manual", epochs: int = 1000, batch_size: int = 16) -> VAE:
    """Training step: creates model, trains it and saves it to disk."""
    print_header("Krok 7: trénink modelu")
    _, seq_len = get_fasta_file_dimensions(path)
    model = VAE(
        num_aa_types=23,
        dim_latent_vars=2,
        dim_msa_vars=seq_len,
        num_hidden_units=seq_len * 3,
        activation_func="relu",
        regularization=1e-4,
    )
    model.compute_output_shape(input_shape=(None, 23 * seq_len))

    ds = tf.data.Dataset.from_generator(
        lambda: read_fasta_as_one_hot_encoded(path),
        tf.int8,
    )
    ds = ds.shuffle(1000)
    ds = ds.batch(batch_size)

    model.compile(optimizer=tf.keras.optimizers.Adam(), run_eagerly=True)
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="loss",
        patience=10,
        restore_best_weights=True,
    )
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        model_out,
        monitor="loss",
        mode="min",
        save_best_only=True,
    )
    history = model.fit(
        ds,
        epochs=epochs,
        verbose=1,
        callbacks=[early_stopping, checkpoint],
    )
    model.save(model_out)
    print(f"Model uložen do: {model_out}")
    print("Poslední záznam loss:")
    print(history.history["loss"])
    return model


def step_8_train_dca_model(fasta_path: str, model_out: str = "trained_dca_manual.pkl") -> object:
    """Fit the mean-field DCA model to a FASTA alignment and save it."""
    print_header("Krok 8: trénink DCA modelu")
    from dca.dca_class import dca

    dca_model = dca(fasta_path)
    dca_model.mean_field()
    output_path = Path(model_out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as file_handle:
        pickle.dump(dca_model, file_handle)
    print(f"Natrénovaný DCA model uložen do: {output_path}")
    return dca_model


def _load_trained_dca_model(path: str):
    """Load a DCA model saved by step 8."""
    with open(path, "rb") as file_handle:
        dca_model = pickle.load(file_handle)
    if (
        not callable(getattr(dca_model, "compute_Hamiltonian", None))
        or not hasattr(dca_model, "couplings")
        or not hasattr(dca_model, "localfields")
    ):
        raise ValueError(f"Soubor neobsahuje natrénovaný DCA model: {path}")
    return dca_model


def step_10_plot_latent_space(model_path: str, fasta_path: str, output_path: str = "latent_scatter.png") -> None:
    """Visualization step: encode sequences and plot their 2D latent coordinates."""
    print_header("Krok 10: zobrazení latentního prostoru")
    model = tf.keras.models.load_model(model_path, compile=False)
    ds = tf.data.Dataset.from_generator(
        lambda: read_fasta_as_one_hot_encoded(fasta_path),
        tf.int8,
    )
    ds = ds.batch(32)
    z_mean, _, _ = model.encoder.predict(ds)

    plt.figure(figsize=(7, 7))
    plt.scatter(z_mean[:, 0], z_mean[:, 1], s=20, alpha=0.8)
    plt.title("Latent space")
    plt.xlabel("z0")
    plt.ylabel("z1")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.show()
    print(f"Obrázek uložen do: {output_path}")


def step_11_plot_decoder_grid(model_path: str, output_path: str = "latent_decoder_map.png", grid_size: int = 25) -> None:
    """Visualization step: sample latent grid and show a decoder map."""
    print_header("Krok 11: mapa decoderu v latentním prostoru")
    model = tf.keras.models.load_model(model_path, compile=False)
    coords = np.linspace(-3, 3, grid_size)
    grid_x, grid_y = np.meshgrid(coords, coords)
    latent = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    decoded = model.decoder.predict(latent, verbose=0)
    scores = decoded.mean(axis=(1, 2))
    heatmap = scores.reshape(grid_size, grid_size)

    plt.figure(figsize=(6, 6))
    plt.imshow(heatmap, origin="lower", cmap="viridis", extent=[-3, 3, -3, 3])
    plt.colorbar(label="decoded mean activity")
    plt.title("Decoder latent map")
    plt.xlabel("z0")
    plt.ylabel("z1")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.show()
    print(f"Obrázek uložen do: {output_path}")


def step_1_load_existing_model_and_plot(
    model_path: str,
    fasta_path: str,
    output_path: str = "loaded_model_latent.png",
) -> VAE:
    """Load an already trained model and plot it without retraining."""
    print_header("Krok 1: načtení už natrénovaného modelu a vizualizace")
    trained_model = tf.keras.models.load_model(model_path, compile=False)
    ds = tf.data.Dataset.from_generator(
        lambda: read_fasta_as_one_hot_encoded(fasta_path),
        tf.int8,
    )
    ds = ds.batch(32)
    z_mean, _, _ = trained_model.encoder.predict(ds)

    plt.figure(figsize=(7, 7))
    plt.scatter(z_mean[:, 0], z_mean[:, 1], s=20, alpha=0.9)
    plt.title(f"Loaded model: {model_path}")
    plt.xlabel("z0")
    plt.ylabel("z1")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.show()
    print(f"Načtený model byl vizualizován a uložen do: {output_path}")
    return trained_model


def _get_axis_values(model_path: str, fasta_path: str) -> int:
    """Use the original application's latent extent calculation."""
    model = tf.keras.models.load_model(model_path, compile=False)
    dataset = tf.data.Dataset.from_generator(
        lambda: read_fasta_as_one_hot_encoded(fasta_path), tf.int8
    ).batch(1)
    z_mean, _, _ = model.encoder.predict(dataset, verbose=0)
    largest_value = abs(max(z_mean.min(), z_mean.max()))
    return int(np.ceil(largest_value))


def _make_grid_msa(model_path: str, output_path: str, dimension: int, resolution: int, batch_size: int = 10000) -> np.ndarray:
    """Copy the original application's decoder-grid-to-FASTA procedure."""
    model = tf.keras.models.load_model(model_path, compile=False)
    sampling_set = np.linspace(-dimension, dimension, resolution)
    mesh = np.meshgrid(sampling_set, sampling_set)
    coordinates = np.vstack(np.array(mesh).transpose())

    with open(output_path, "w") as file_handle:
        for batch_index in range(0, coordinates.shape[0], batch_size):
            latent_batch = coordinates[batch_index:batch_index + batch_size]
            latent_output = model.decoder.predict(latent_batch, verbose=0)
            sequences = []
            for sequence_matrix in latent_output:
                sequence = "".join(
                    next(key for key, value in seq_code.items() if value == index)
                    for index in np.argsort(sequence_matrix, axis=0)[-1, :]
                )
                sequences.append(sequence)
            for index, (x_value, y_value) in enumerate(latent_batch):
                file_handle.write(f"> {x_value} {y_value}\n{sequences[index]}\n")
    return coordinates


def step_9_generate_hamiltonian_map(
    model_path: str,
    fasta_path: str,
    output_path: Optional[str] = None,
    resolution: int = 500,
    dca_model_path: Optional[str] = None,
) -> str:
    """Generate the landscape using the DCA model saved by step 7."""
    print_header("Krok 9: generování originální Hamiltonian mapy")

    model_directory = Path(model_path)
    model_directory.mkdir(parents=True, exist_ok=True)
    landscape_path = model_directory / "temp_landscape.fasta"
    output_pickle = Path(output_path) if output_path else model_directory / "latent_generative_landscape.pkl"
    trained_dca_path = Path(dca_model_path) if dca_model_path else model_directory.parent / "trained_dca_manual.pkl"
    if not trained_dca_path.is_file():
        raise FileNotFoundError(
            f"Natrénovaný DCA model nebyl nalezen: {trained_dca_path}. "
            "Nejprve spusť krok 8 nebo nastav dca_model_path."
        )

    dimension = _get_axis_values(model_path, fasta_path)
    coordinates = _make_grid_msa(model_path, str(landscape_path), dimension, resolution)

    dca_model = _load_trained_dca_model(str(trained_dca_path))
    grid_hamiltonians, _ = dca_model.compute_Hamiltonian(str(landscape_path))
    output_grid = np.zeros((coordinates.shape[0], 3))
    output_grid[:, :2] = coordinates
    output_grid[:, 2] = grid_hamiltonians

    _, sequence_length = get_fasta_file_dimensions(fasta_path)
    with open(fasta_path, "rb") as file_handle:
        training_sequences = base64.b64encode(file_handle.read())
    with open(landscape_path, "rb") as file_handle:
        landscape_sequences = base64.b64encode(file_handle.read())
    model = tf.keras.models.load_model(model_path, compile=False)
    output_pickle.parent.mkdir(parents=True, exist_ok=True)
    with bz2.BZ2File(output_pickle, "wb") as file_handle:
        pickle.dump([
            str(model_path),
            output_grid,
            sequence_length,
            model.get_weights(),
            training_sequences,
            landscape_sequences,
        ], file_handle)
    landscape_path.unlink()
    print(f"Originální Hamiltonian mapa uložena do: {output_pickle}")
    return str(output_pickle)


def _load_original_landscape_payload(path: str) -> list:
    """Read the compressed payload produced by the original web application."""
    with bz2.BZ2File(path, "rb") as file_handle:
        payload = pickle.load(file_handle)
    if not isinstance(payload, list) or len(payload) < 2:
        raise ValueError("Soubor není originální latent_generative_landscape.pkl.")
    return payload


def _load_original_landscape(path: str):
    """Read the grid from the compressed format produced by the original web application."""
    payload = _load_original_landscape_payload(path)
    grid = np.asarray(payload[1])
    if grid.ndim != 2 or grid.shape[1] < 3:
        raise ValueError("Landscape neobsahuje tabulku [x, y, Hamiltonian].")
    return grid


def _grid_arrays(grid: np.ndarray):
    """Match the original plot's x/y ordering and image orientation."""
    grid = grid[np.lexsort((grid[:, 1], grid[:, 0]))]
    pixels = grid[grid[:, 0] == grid[0, 0]].shape[0]
    image_grid = np.zeros((pixels, pixels))
    count = 0
    for i in range(pixels):
        for j in range(pixels):
            image_grid[j, i] = grid[count, 2]
            count += 1
    return grid, image_grid, pixels


def step_12_plot_dca_model(
    dca_pickle_path: str,
    output_path: str = "dca_map.png",
) -> None:
    """Display the DCA Hamiltonian map without VAE re-encoding overlays."""
    print_header("Krok 12: zobrazení DCA Hamiltonovy mapy")
    grid = _load_original_landscape(dca_pickle_path)
    grid, image_grid, _ = _grid_arrays(grid)

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(
        image_grid,
        origin="lower",
        extent=[grid[0, 0], grid[-1, 0], grid[0, 1], grid[-1, 1]],
        cmap="viridis",
        aspect="auto",
    )
    figure.colorbar(image, ax=axis, label="Hamiltonian")
    axis.set(title="DCA Hamiltonian mapa", xlabel="z0", ylabel="z1")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"DCA Hamiltonova mapa uložena do: {output_path}")


def step_13_plot_dca_3d(dca_pickle_path: str, output_path: str = "dca_3d.html") -> None:
    """Visualization step: save the DCA/Hamiltonian landscape as an interactive 3D HTML."""
    print_header("Krok 13: interaktivní 3D DCA mapa")
    import plotly.graph_objects as go

    grid = _load_original_landscape(dca_pickle_path)
    grid, image_grid, pixels = _grid_arrays(grid)
    x_axis = np.linspace(grid[0, 0], grid[-1, 0], pixels)
    y_axis = np.linspace(grid[0, 1], grid[-1, 1], pixels)
    x, y = np.meshgrid(x_axis, y_axis)
    figure = go.Figure(data=[go.Surface(x=x, y=y, z=image_grid, colorscale="Viridis")])
    figure.update_layout(title="DCA/Hamiltonian landscape", scene=dict(xaxis_title="z0", yaxis_title="z1", zaxis_title="Hamiltonian"))
    figure.write_html(output_path)
    print(f"Interaktivní 3D mapa uložena do: {output_path}")


def _landscape_training_records(payload: list):
    """Load the original training FASTA records embedded in a landscape file."""
    if len(payload) < 5 or not isinstance(payload[4], (bytes, str)):
        raise ValueError("Landscape neobsahuje vložené trénovací FASTA sekvence.")
    fasta_data = base64.b64decode(payload[4]).decode("utf-8")
    records = list(SeqIO.parse(io.StringIO(fasta_data), "fasta"))
    if not records:
        raise ValueError("V landscape souboru nebyly nalezeny žádné trénovací sekvence.")
    return records


def _resolve_sequence_index(records, selector: str) -> int:
    """Resolve a FASTA header or zero-based sequence index."""
    matches = [
        index
        for index, record in enumerate(records)
        if selector == record.id or selector == record.description
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Výběr sekvence '{selector}' odpovídá více záznamům FASTA.")

    try:
        sequence_index = int(selector)
    except ValueError as error:
        raise ValueError(
            f"Sekvence '{selector}' nebyla nalezena jako ID/hlavička ani index."
        ) from error
    if sequence_index < 0 or sequence_index >= len(records):
        raise ValueError(
            f"Index sekvence {sequence_index} je mimo rozsah 0 až {len(records) - 1}."
        )
    return sequence_index


def _sequence_identity_percent(first: str, second: str) -> float:
    """Return exact positional identity for two aligned sequences."""
    if len(first) != len(second):
        raise ValueError("Porovnávané sekvence musí mít stejnou délku.")
    if not first:
        raise ValueError("Nelze porovnat prázdné sekvence.")
    return 100.0 * sum(a == b for a, b in zip(first, second)) / len(first)


def _encode_sequence_batch(
    sequences: list[str],
    sequence_names: Optional[list[str]] = None,
) -> np.ndarray:
    """Encode aligned amino-acid sequences using the project's 23-symbol alphabet."""
    if not sequences or not sequences[0]:
        raise ValueError("Trénovací FASTA sekvence jsou prázdné.")
    sequence_length = len(sequences[0])
    if any(len(sequence) != sequence_length for sequence in sequences):
        raise ValueError("Trénovací FASTA sekvence nemají stejnou délku.")
    if sequence_names is None:
        sequence_names = [str(index) for index in range(len(sequences))]
    if len(sequence_names) != len(sequences):
        raise ValueError("Počet názvů sekvencí neodpovídá jejich počtu.")

    encoded = np.zeros((len(sequences), 23, sequence_length), dtype=np.float32)
    for sequence_index, sequence in enumerate(sequences):
        for position, amino_acid in enumerate(sequence.upper()):
            code = seq_code.get(amino_acid)
            if code is None:
                raise ValueError(
                    f"Nepodporovaný znak '{amino_acid}' v sekvenci "
                    f"{sequence_names[sequence_index]} na pozici {position + 1}."
                )
            codes = [code] if isinstance(code, int) else list(code)
            if not codes or any(not isinstance(item, int) or not 0 <= item < 23 for item in codes):
                raise ValueError(
                    f"Neplatné kódování znaku '{amino_acid}' v sekvenci "
                    f"{sequence_names[sequence_index]} na pozici {position + 1}."
                )
            encoded[sequence_index, codes, position] = 1.0 / len(codes)
    return encoded


def _correlation_coefficients(
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Return Pearson/Spearman coefficients and p-values when they are defined."""
    from scipy.stats import pearsonr, spearmanr

    if first.size < 2 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return None, None, None, None
    pearson_correlation, pearson_p_value = pearsonr(first, second)
    spearman_correlation, spearman_p_value = spearmanr(first, second)
    return (
        float(pearson_correlation),
        float(pearson_p_value),
        float(spearman_correlation),
        float(spearman_p_value),
    )


def _format_correlation(value: Optional[float], p_value: Optional[float]) -> str:
    if value is None or p_value is None or not np.isfinite(value) or not np.isfinite(p_value):
        return "nedefinováno"
    return f"r={value:.3f}, p={p_value:.3g}"


def _dca_residue_contributions(sequence: str, dca_model):
    """Split the DCA Hamiltonian into per-position field and pair contributions."""
    symbol_dict = getattr(dca_model, "symboldict", None)
    if not isinstance(symbol_dict, dict) or not symbol_dict:
        raise ValueError("DCA model neobsahuje platný slovník aminokyselin.")
    alphabet_size = len(symbol_dict)
    symbol_indices = list(symbol_dict.values())
    if sorted(symbol_indices) != list(range(alphabet_size)):
        raise ValueError("DCA model používá neplatné indexy aminokyselin.")

    localfields = np.asarray(dca_model.localfields, dtype=np.float64)
    couplings = np.asarray(dca_model.couplings, dtype=np.float64)
    sequence_length = len(sequence)
    if localfields.shape != (alphabet_size, sequence_length):
        raise ValueError("Rozměry lokálních polí DCA neodpovídají sekvenci.")
    if couplings.shape != (
        sequence_length,
        sequence_length,
        alphabet_size,
        alphabet_size,
    ):
        raise ValueError("Rozměry vazeb DCA neodpovídají sekvenci.")
    if not np.isfinite(localfields).all() or not np.isfinite(couplings).all():
        raise ValueError("DCA model obsahuje neplatná pole nebo vazby.")

    ambiguous_symbols = {
        "B": "DN",
        "Z": "EQ",
        "J": "IL",
        "X": "ACDEFGHIKLMNPQRSTVWY",
    }
    probabilities = np.zeros((sequence_length, alphabet_size), dtype=np.float64)
    for position, residue in enumerate(sequence.upper()):
        residues = residue if residue in symbol_dict else ambiguous_symbols.get(residue)
        if residues is None or any(symbol not in symbol_dict for symbol in residues):
            raise ValueError(
                f"Znak '{residue}' na pozici {position + 1} nelze ohodnotit "
                "použitým DCA modelem."
            )
        indices = [symbol_dict[symbol] for symbol in residues]
        probabilities[position, indices] = 1.0 / len(indices)

    field_contributions = -np.einsum(
        "ia,ai->i",
        probabilities,
        localfields,
    )
    pair_contributions = np.zeros(sequence_length, dtype=np.float64)
    for position in range(sequence_length - 1):
        pair_scores = -np.einsum(
            "a,jab,jb->j",
            probabilities[position],
            couplings[position, position + 1:],
            probabilities[position + 1:],
            optimize=True,
        )
        pair_contributions[position] += pair_scores.sum() / 2.0
        pair_contributions[position + 1:] += pair_scores / 2.0

    return field_contributions, pair_contributions, field_contributions + pair_contributions


def step_14_plot_dca_sequences(
    dca_pickle_path: str,
    vae_model,
    output_path: str = "dca_sequences.html",
    sequence: Optional[Union[str, list[str]]] = None,
    similarity_threshold: Optional[float] = None,
    three_dimensional: bool = False,
) -> None:
    """Plot an interactive DCA map with optional highlighting for one or more sequences."""
    print_header("Krok 14: interaktivní DCA mapa sekvencí")
    import plotly.graph_objects as go

    if (sequence is None) != (similarity_threshold is None):
        raise ValueError(
            "Pro krok 14 zadej společně --sequence a --similarity-threshold."
        )
    if isinstance(sequence, list) and not sequence:
        raise ValueError("Seznam vybraných sekvencí pro krok 14 nesmí být prázdný.")
    if similarity_threshold is not None and not 0 <= similarity_threshold <= 100:
        raise ValueError("Hranice podobnosti pro krok 14 musí být v rozsahu 0 až 100 procent.")

    payload = _load_original_landscape_payload(dca_pickle_path)
    grid = np.asarray(payload[1])
    if grid.ndim != 2 or grid.shape[1] < 3:
        raise ValueError("Landscape neobsahuje tabulku [x, y, Hamiltonian].")
    grid, image_grid, pixels = _grid_arrays(grid)
    records = _landscape_training_records(payload)

    sequences = [str(record.seq).upper() for record in records]
    sequence_length = len(sequences[0])
    encoded_sequences = _encode_sequence_batch(
        sequences,
        [record.id for record in records],
    )

    latent_coordinates, _, _ = vae_model.encoder.predict(
        encoded_sequences.reshape(len(sequences), 23 * sequence_length),
        batch_size=2048,
        verbose=0,
    )
    if latent_coordinates.ndim != 2 or latent_coordinates.shape[1] < 2:
        raise ValueError("VAE encoder nevrátil alespoň dvě latentní souřadnice.")
    if latent_coordinates.shape[0] != len(records):
        raise ValueError("Počet latentních souřadnic neodpovídá počtu FASTA sekvencí.")

    from scipy.spatial import cKDTree

    landscape_tree = cKDTree(grid[:, :2])
    _, nearest_grid_indices = landscape_tree.query(latent_coordinates[:, :2], k=1)
    sequence_hamiltonians = grid[nearest_grid_indices, 2]

    selected_indices = []
    identities = None
    similar_indices = set()
    if sequence is not None:
        selectors = sequence if isinstance(sequence, list) else [sequence]
        selected_indices = [
            _resolve_sequence_index(records, selector) for selector in selectors
        ]
        if len(set(selected_indices)) != len(selected_indices):
            raise ValueError("Vybrané sekvence pro krok 14 obsahují duplicity.")
        selected_sequences = [sequences[index] for index in selected_indices]
        identities = [
            max(
                _sequence_identity_percent(selected_sequence, item)
                for selected_sequence in selected_sequences
            )
            for item in sequences
        ]
        similar_indices = {
            index
            for index, identity in enumerate(identities)
            if identity >= similarity_threshold and index not in selected_indices
        }

    x_axis = np.linspace(grid[0, 0], grid[-1, 0], pixels)
    y_axis = np.linspace(grid[0, 1], grid[-1, 1], pixels)
    figure = go.Figure()
    if three_dimensional:
        x_surface, y_surface = np.meshgrid(x_axis, y_axis)
        figure.add_trace(
            go.Surface(
                x=x_surface,
                y=y_surface,
                z=image_grid,
                colorscale="Viridis",
                colorbar=dict(title="Hamiltonian"),
                name="DCA landscape",
            )
        )
        x_upper = np.clip(
            np.searchsorted(x_axis, latent_coordinates[:, 0]), 0, pixels - 1
        )
        y_upper = np.clip(
            np.searchsorted(y_axis, latent_coordinates[:, 1]), 0, pixels - 1
        )
        x_lower = np.maximum(x_upper - 1, 0)
        y_lower = np.maximum(y_upper - 1, 0)
        x_indices = np.where(
            np.abs(x_axis[x_upper] - latent_coordinates[:, 0])
            < np.abs(x_axis[x_lower] - latent_coordinates[:, 0]),
            x_upper,
            x_lower,
        )
        y_indices = np.where(
            np.abs(y_axis[y_upper] - latent_coordinates[:, 1])
            < np.abs(y_axis[y_lower] - latent_coordinates[:, 1]),
            y_upper,
            y_lower,
        )
        sequence_heights = image_grid[y_indices, x_indices] + 0.4
    else:
        figure.add_trace(
            go.Heatmap(
                x=x_axis,
                y=y_axis,
                z=image_grid,
                colorscale="Viridis",
                colorbar=dict(title="Hamiltonian"),
                hovertemplate="z0: %{x:.3f}<br>z1: %{y:.3f}<br>Hamiltonian: %{z:.3f}<extra></extra>",
                name="DCA landscape",
            )
        )

    def add_sequence_trace(
        indices,
        name: str,
        color: str,
        size: int,
    ) -> None:
        customdata = [
            [
                records[index].description,
                f"{identities[index]:.1f}%" if identities is not None else "N/A",
                float(identities[index]) if identities is not None else None,
                float(sequence_hamiltonians[index]),
                records[index].id,
            ]
            for index in indices
        ]
        marker = dict(color=color, size=size, line=dict(width=0.5, color="white"))
        hovertemplate = (
            "<b>%{customdata[0]}</b><br>"
            "ID: %{customdata[4]}<br>"
            "DCA Hamiltonian (nejbližší bod landscape): %{customdata[3]:.4f}<br>"
            "Sekvenční podobnost vůči nejpodobnější vybrané: %{customdata[1]}<br>"
            "z0: %{x:.3f}<br>z1: %{y:.3f}"
        )
        if three_dimensional:
            figure.add_trace(
                go.Scatter3d(
                    x=latent_coordinates[indices, 0],
                    y=latent_coordinates[indices, 1],
                    z=sequence_heights[indices],
                    mode="markers",
                    name=name,
                    customdata=customdata,
                    marker=marker,
                    hovertemplate=hovertemplate + "<extra></extra>",
                )
            )
        else:
            figure.add_trace(
                go.Scatter(
                    x=latent_coordinates[indices, 0],
                    y=latent_coordinates[indices, 1],
                    mode="markers",
                    name=name,
                    customdata=customdata,
                    marker=marker,
                    hovertemplate=hovertemplate + "<extra></extra>",
                )
            )

    base_trace_index = None
    similar_trace_index = None
    if not selected_indices:
        add_sequence_trace(list(range(len(records))), "Sekvence", "#ffffff", 7)
        title = "DCA landscape se sekvencemi"
    else:
        base_indices = [
            index
            for index in range(len(records))
            if index not in selected_indices
        ]
        base_trace_index = len(figure.data)
        add_sequence_trace(base_indices, "Ostatní sekvence", "#1f77b4", 6)
        similar_trace_index = len(figure.data)
        add_sequence_trace([], "Podobné sekvence", "#00e5ff", 9)
        add_sequence_trace(selected_indices, "Vybrané sekvence", "#ff3030", 13)
        if len(selected_indices) == 1:
            title = f"DCA landscape – {records[selected_indices[0]].id}"
        else:
            title = f"DCA landscape – {len(selected_indices)} vybraných sekvencí"

    layout = dict(
        title=title,
        template="plotly_dark",
        height=800,
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=30, t=90, b=55),
    )
    if three_dimensional:
        layout["scene"] = dict(
            xaxis_title="z0",
            yaxis_title="z1",
            zaxis_title="Hamiltonian",
        )
    else:
        layout["xaxis_title"] = "z0"
        layout["yaxis_title"] = "z1"
        layout["xaxis"] = dict(scaleanchor="y", scaleratio=1)
    figure.update_layout(**layout)
    post_script = None
    if selected_indices:
        post_script = """
        (function () {
            const graph = document.getElementById('{plot_id}');
            const baseTraceIndex = __BASE_TRACE_INDEX__;
            const similarTraceIndex = __SIMILAR_TRACE_INDEX__;
            const initialTrace = graph.data[baseTraceIndex];
            const allPoints = {
                x: Array.from(initialTrace.x),
                y: Array.from(initialTrace.y),
                z: initialTrace.z === undefined ? null : Array.from(initialTrace.z),
                customdata: Array.from(initialTrace.customdata)
            };

            const controls = document.createElement('div');
            controls.style.cssText =
                'display:flex;align-items:center;gap:12px;flex-wrap:wrap;' +
                'padding:12px 24px 6px;font:14px Arial,sans-serif;color:#333';
            const label = document.createElement('label');
            label.htmlFor = 'dca-similarity-slider';
            label.textContent = 'Minimální sekvenční identita:';
            const slider = document.createElement('input');
            slider.id = label.htmlFor;
            slider.type = 'range';
            slider.min = '0';
            slider.max = '100';
            slider.step = '0.1';
            slider.value = '__INITIAL_THRESHOLD__';
            slider.style.cssText = 'width: min(420px, 65vw);';
            const output = document.createElement('output');
            output.setAttribute('aria-live', 'polite');
            controls.append(label, slider, output);
            graph.parentNode.insertBefore(controls, graph);

            function applyThreshold() {
                const threshold = Number(slider.value);
                const baseIndices = [];
                const similarIndices = [];
                for (let index = 0; index < allPoints.customdata.length; index += 1) {
                    const identity = Number(allPoints.customdata[index][2]);
                    (identity >= threshold ? similarIndices : baseIndices).push(index);
                }

                function updateTrace(traceIndex, indices, name) {
                    const updates = {
                        x: [indices.map(index => allPoints.x[index])],
                        y: [indices.map(index => allPoints.y[index])],
                        customdata: [indices.map(index => allPoints.customdata[index])],
                        name: [name]
                    };
                    if (allPoints.z !== null) {
                        updates.z = [indices.map(index => allPoints.z[index])];
                    }
                    return Plotly.restyle(graph, updates, [traceIndex]);
                }

                const labelThreshold = Number.isInteger(threshold)
                    ? threshold.toFixed(0)
                    : threshold.toFixed(1);
                output.textContent =
                    labelThreshold + ' % — zvýrazněno ' + similarIndices.length +
                    ' z ' + allPoints.customdata.length + ' sekvencí';
                updateTrace(
                    baseTraceIndex,
                    baseIndices,
                    'Ostatní sekvence (< ' + labelThreshold + ' %)'
                );
                updateTrace(
                    similarTraceIndex,
                    similarIndices,
                    'Podobné sekvence (>= ' + labelThreshold + ' %)'
                );
            }

            slider.addEventListener('input', applyThreshold);
            applyThreshold();
        })();
        """.replace("__BASE_TRACE_INDEX__", str(base_trace_index))
        post_script = post_script.replace(
            "__SIMILAR_TRACE_INDEX__",
            str(similar_trace_index),
        ).replace(
            "__INITIAL_THRESHOLD__",
            f"{similarity_threshold:.12g}",
        )
    with Path(output_path).open("w", encoding="utf-8") as file_handle:
        figure.write_html(
            file_handle,
            include_plotlyjs=True,
            post_script=post_script,
        )
    dimension = "3D" if three_dimensional else "2D"
    print(f"Interaktivní {dimension} mapa sekvencí uložena do: {output_path}")
    if selected_indices:
        print("Vybrané sekvence:")
        for index in selected_indices:
            print(f"  {records[index].description}")
        print(f"Podobných sekvencí nad hranicí: {len(similar_indices)}")


def step_15_evaluate_dca_reconstruction(
    dca_pickle_path: str,
    vae_model,
    csv_output_path: str = "dca_reconstruction_report.csv",
    plot_output_path: str = "dca_reconstruction_correlation.html",
    reconstruction_iterations: Optional[int] = None,
    stop_when_stable: bool = False,
    stability_identity_percent: float = 99.0,
    max_changed_sequences_percent: float = 1.0,
    added_sequences_names: Optional[Union[str, list[str]]] = None,
) -> None:
    """Compare repeated decoder reconstructions with training sequences and DCA scores."""
    print_header("Krok 15: kvalita rekonstrukce sekvencí a korelace s DCA")
    from plotly import graph_objects as go
    from scipy.spatial import cKDTree

    if reconstruction_iterations is None:
        reconstruction_iterations = 10 if stop_when_stable else 1
    if (
        isinstance(reconstruction_iterations, bool)
        or not isinstance(reconstruction_iterations, int)
        or reconstruction_iterations < 1
    ):
        raise ValueError("Počet rekonstrukcí musí být kladné celé číslo.")
    if not np.isfinite(stability_identity_percent) or not 0 <= stability_identity_percent <= 100:
        raise ValueError("Hranice podobnosti pro zastavení musí být v rozsahu 0 až 100 procent.")
    if not np.isfinite(max_changed_sequences_percent) or not 0 <= max_changed_sequences_percent <= 100:
        raise ValueError("Hranice změněných sekvencí musí být v rozsahu 0 až 100 procent.")

    payload = _load_original_landscape_payload(dca_pickle_path)
    grid = np.asarray(payload[1], dtype=np.float64)
    if grid.ndim != 2 or grid.shape[1] < 3 or grid.shape[0] == 0:
        raise ValueError("Landscape neobsahuje tabulku [x, y, Hamiltonian].")
    if not np.isfinite(grid[:, :3]).all():
        raise ValueError("Landscape obsahuje neplatné souřadnice nebo Hamiltonian skóre.")

    records = _landscape_training_records(payload)
    sequences = [str(record.seq).upper() for record in records]
    if added_sequences_names is None:
        added_selectors = []
    elif isinstance(added_sequences_names, str):
        added_selectors = [added_sequences_names]
    elif isinstance(added_sequences_names, list):
        added_selectors = added_sequences_names
        if not added_selectors:
            raise ValueError("Seznam přidaných sekvencí pro krok 15 nesmí být prázdný.")
    else:
        raise ValueError(
            "Přidané sekvence pro krok 15 musí být jedna položka nebo seznam ID/hlaviček."
        )
    added_indices = [
        _resolve_sequence_index(records, selector) for selector in added_selectors
    ]
    if len(set(added_indices)) != len(added_indices):
        raise ValueError("Přidané sekvence pro krok 15 obsahují duplicity.")
    added_index_set = set(added_indices)
    encoded_sequences = _encode_sequence_batch(
        sequences,
        [record.id for record in records],
    )
    model_inputs = encoded_sequences.reshape(len(sequences), -1)
    original_latent, _, _ = vae_model.encoder.predict(
        model_inputs,
        batch_size=2048,
        verbose=0,
    )
    if (
        original_latent.ndim != 2
        or original_latent.shape[0] != len(records)
        or original_latent.shape[1] < 2
        or not np.isfinite(original_latent).all()
    ):
        raise ValueError("VAE encoder nevrátil platné latentní souřadnice.")

    amino_acids_by_code = {
        code: amino_acid
        for amino_acid, code in seq_code.items()
        if isinstance(code, int)
    }
    if len(amino_acids_by_code) != 23:
        raise ValueError("Abeceda sekvencí neobsahuje přesně 23 aminokyselinových symbolů.")

    landscape_tree = cKDTree(grid[:, :2])
    original_distances, original_grid_indices = landscape_tree.query(
        original_latent[:, :2],
        k=1,
    )
    original_dca_scores = grid[original_grid_indices, 2]

    current_sequences = sequences
    current_latent = original_latent
    previous_dca_scores = original_dca_scores
    iteration_history = []
    iteration_plot_data = []
    identity_to_previous = np.full(len(records), np.nan, dtype=np.float64)
    changed_sequence_percent = 0.0
    stop_reason = "dosažen maximální počet průchodů"
    for iteration in range(1, reconstruction_iterations + 1):
        decoder_probabilities = vae_model.decoder.predict(
            current_latent,
            batch_size=2048,
            verbose=0,
        )
        if (
            decoder_probabilities.ndim != 3
            or decoder_probabilities.shape[0] != len(records)
            or decoder_probabilities.shape[1] != 23
            or decoder_probabilities.shape[2] != encoded_sequences.shape[2]
        ):
            raise ValueError("VAE decoder nevrátil výstup se správným tvarem sekvencí.")
        if not np.isfinite(decoder_probabilities).all():
            raise ValueError("VAE decoder vrátil neplatné hodnoty.")
        if (
            not np.issubdtype(decoder_probabilities.dtype, np.floating)
            or np.any(decoder_probabilities < 0)
            or not np.allclose(decoder_probabilities.sum(axis=1), 1.0, atol=1e-4)
        ):
            raise ValueError("Výstup VAE decoderu neobsahuje platná pravděpodobnostní rozdělení.")

        reconstructed_sequences = [
            "".join(amino_acids_by_code[code] for code in sequence_codes)
            for sequence_codes in np.argmax(decoder_probabilities, axis=1)
        ]
        identity_to_previous = np.asarray(
            [
                _sequence_identity_percent(previous, reconstructed)
                for previous, reconstructed in zip(current_sequences, reconstructed_sequences)
            ],
            dtype=np.float64,
        )
        changed_sequence_percent = 100.0 * np.mean(identity_to_previous < 100.0)

        reconstructed_encoded = _encode_sequence_batch(
            reconstructed_sequences,
            [record.id for record in records],
        ).reshape(len(records), -1)
        reconstructed_latent, _, _ = vae_model.encoder.predict(
            reconstructed_encoded,
            batch_size=2048,
            verbose=0,
        )
        if (
            reconstructed_latent.ndim != 2
            or reconstructed_latent.shape[0] != len(records)
            or reconstructed_latent.shape[1] < 2
            or not np.isfinite(reconstructed_latent).all()
        ):
            raise ValueError("VAE encoder nevrátil platné souřadnice rekonstruovaných sekvencí.")

        reconstructed_distances, reconstructed_grid_indices = landscape_tree.query(
            reconstructed_latent[:, :2],
            k=1,
        )
        reconstructed_dca_scores = grid[reconstructed_grid_indices, 2]
        identity_to_original = np.asarray(
            [
                _sequence_identity_percent(original, reconstructed)
                for original, reconstructed in zip(sequences, reconstructed_sequences)
            ],
            dtype=np.float64,
        )
        input_grid_indices = landscape_tree.query(current_latent[:, :2], k=1)[1]
        input_dca_scores = grid[input_grid_indices, 2]
        iteration_plot_data.append(
            {
                "iteration": iteration,
                "identity_percent": identity_to_original.copy(),
                "identity_to_previous_percent": identity_to_previous.copy(),
                "reconstructed_dca_scores": reconstructed_dca_scores.copy(),
                "dca_score_changes": (
                    reconstructed_dca_scores - original_dca_scores
                ).copy(),
                "dca_change_from_previous": (
                    reconstructed_dca_scores - previous_dca_scores
                ).copy(),
            }
        )
        iteration_history.extend(
            {
                "sequence_id": record.id,
                "is_added_sequence": "true" if index in added_index_set else "false",
                "iteration": iteration,
                "input_sequence": current_sequences[index],
                "reconstructed_sequence": reconstructed_sequences[index],
                "identity_to_input_percent": f"{identity_to_previous[index]:.4f}",
                "identity_to_original_percent": f"{identity_to_original[index]:.4f}",
                "changed_sequences_percent": f"{changed_sequence_percent:.4f}",
                "input_dca_hamiltonian": f"{input_dca_scores[index]:.8f}",
                "reconstructed_dca_hamiltonian": f"{reconstructed_dca_scores[index]:.8f}",
                "dca_hamiltonian_change_from_original": (
                    f"{reconstructed_dca_scores[index] - original_dca_scores[index]:.8f}"
                ),
                "reconstructed_nearest_grid_distance": f"{reconstructed_distances[index]:.8f}",
            }
            for index, record in enumerate(records)
        )

        mean_identity_to_previous = float(np.mean(identity_to_previous))
        print(
            f"Průchod {iteration}/{reconstruction_iterations}: "
            f"průměrná shoda s předchozím vstupem {mean_identity_to_previous:.2f} %, "
            f"změněno sekvencí {changed_sequence_percent:.2f} %, "
            f"průměrná změna DCA oproti originálu "
            f"{np.mean(reconstructed_dca_scores - original_dca_scores):.6f}"
        )
        current_sequences = reconstructed_sequences
        current_latent = reconstructed_latent
        previous_dca_scores = reconstructed_dca_scores
        if stop_when_stable and (
            mean_identity_to_previous >= stability_identity_percent
            or changed_sequence_percent <= max_changed_sequences_percent
        ):
            stop_reason = "dosažena podmínka stability"
            break

    reconstructed_sequences = current_sequences
    reconstructed_latent = current_latent
    identity_percentages = np.asarray(
        [
            _sequence_identity_percent(original, reconstructed)
            for original, reconstructed in zip(sequences, reconstructed_sequences)
        ],
        dtype=np.float64,
    )
    mutation_percentages = 100.0 - identity_percentages
    decoder_confidence_percentages = (
        np.max(decoder_probabilities, axis=1).mean(axis=1) * 100.0
    )
    clipped_probabilities = np.clip(
        decoder_probabilities,
        np.finfo(decoder_probabilities.dtype).tiny,
        1.0,
    )
    decoder_uncertainty_percentages = (
        -np.sum(
            clipped_probabilities * np.log(clipped_probabilities),
            axis=1,
            dtype=np.float64,
        ).mean(axis=1)
        / np.log(23)
        * 100.0
    )
    reconstructed_distances, reconstructed_grid_indices = landscape_tree.query(
        reconstructed_latent[:, :2],
        k=1,
    )
    reconstructed_dca_scores = grid[reconstructed_grid_indices, 2]
    dca_score_changes = reconstructed_dca_scores - original_dca_scores

    csv_path = Path(csv_output_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    iteration_csv_path = csv_path.with_name(f"{csv_path.stem}_iterations.csv")
    iteration_fieldnames = [
        "sequence_id",
        "is_added_sequence",
        "iteration",
        "input_sequence",
        "reconstructed_sequence",
        "identity_to_input_percent",
        "identity_to_original_percent",
        "changed_sequences_percent",
        "input_dca_hamiltonian",
        "reconstructed_dca_hamiltonian",
        "dca_hamiltonian_change_from_original",
        "reconstructed_nearest_grid_distance",
    ]
    with iteration_csv_path.open("w", newline="", encoding="utf-8-sig") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=iteration_fieldnames)
        writer.writeheader()
        writer.writerows(iteration_history)

    fieldnames = [
        "sequence_id",
        "description",
        "is_added_sequence",
        "original_sequence",
        "reconstructed_sequence",
        "reconstruction_iterations",
        "identity_to_previous_iteration_percent",
        "changed_sequences_percent",
        "identity_percent",
        "changed_percent",
        "decoder_mean_confidence_percent",
        "decoder_normalized_entropy_percent",
        "original_z0",
        "original_z1",
        "original_dca_hamiltonian",
        "original_nearest_grid_distance",
        "reconstructed_z0",
        "reconstructed_z1",
        "reconstructed_dca_hamiltonian",
        "reconstructed_nearest_grid_distance",
        "dca_hamiltonian_change",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, record in enumerate(records):
            writer.writerow(
                {
                    "sequence_id": record.id,
                    "description": record.description,
                    "is_added_sequence": "true" if index in added_index_set else "false",
                    "original_sequence": sequences[index],
                    "reconstructed_sequence": reconstructed_sequences[index],
                    "reconstruction_iterations": iteration,
                    "identity_to_previous_iteration_percent": f"{identity_to_previous[index]:.4f}",
                    "changed_sequences_percent": f"{changed_sequence_percent:.4f}",
                    "identity_percent": f"{identity_percentages[index]:.4f}",
                    "changed_percent": f"{mutation_percentages[index]:.4f}",
                    "decoder_mean_confidence_percent": f"{decoder_confidence_percentages[index]:.4f}",
                    "decoder_normalized_entropy_percent": f"{decoder_uncertainty_percentages[index]:.4f}",
                    "original_z0": f"{original_latent[index, 0]:.8f}",
                    "original_z1": f"{original_latent[index, 1]:.8f}",
                    "original_dca_hamiltonian": f"{original_dca_scores[index]:.8f}",
                    "original_nearest_grid_distance": f"{original_distances[index]:.8f}",
                    "reconstructed_z0": f"{reconstructed_latent[index, 0]:.8f}",
                    "reconstructed_z1": f"{reconstructed_latent[index, 1]:.8f}",
                    "reconstructed_dca_hamiltonian": f"{reconstructed_dca_scores[index]:.8f}",
                    "reconstructed_nearest_grid_distance": f"{reconstructed_distances[index]:.8f}",
                    "dca_hamiltonian_change": f"{dca_score_changes[index]:.8f}",
                }
            )

    print(f"Dokončeno průchodů: {iteration}; {stop_reason}.")
    best_index = int(np.argmax(identity_percentages))
    worst_index = int(np.argmin(identity_percentages))
    noisiest_index = int(np.argmax(decoder_uncertainty_percentages))
    print(f"Vyhodnoceno sekvencí: {len(records)}")
    print(
        "Shoda rekonstrukcí: "
        f"průměr {np.mean(identity_percentages):.2f} %, "
        f"medián {np.median(identity_percentages):.2f} %"
    )
    print(
        "Změněné pozice: "
        f"průměr {np.mean(mutation_percentages):.2f} %, "
        f"medián {np.median(mutation_percentages):.2f} %"
    )
    print(
        "Nejistota decoderu (normalizovaná entropie): "
        f"průměr {np.mean(decoder_uncertainty_percentages):.2f} %, "
        f"medián {np.median(decoder_uncertainty_percentages):.2f} %; "
        f"průměrná jistota {np.mean(decoder_confidence_percentages):.2f} %"
    )
    print(
        f"Nejvíce změněná sekvence: {records[worst_index].description}; "
        f"shoda {identity_percentages[worst_index]:.2f} %, "
        f"změněno {mutation_percentages[worst_index]:.2f} %"
    )
    print(
        f"Nejvyšší shoda: {records[best_index].description}; "
        f"{identity_percentages[best_index]:.2f} %"
    )
    print(
        f"Nejistější rekonstrukce: {records[noisiest_index].description}; "
        f"entropie {decoder_uncertainty_percentages[noisiest_index]:.2f} %, "
        f"průměrná jistota {decoder_confidence_percentages[noisiest_index]:.2f} %"
    )

    correlations = {
        "původní sekvence": _correlation_coefficients(
            identity_percentages,
            original_dca_scores,
        ),
        "rekonstruovaná sekvence": _correlation_coefficients(
            identity_percentages,
            reconstructed_dca_scores,
        ),
        "změna skóre (rekonstrukce - původní)": _correlation_coefficients(
            identity_percentages,
            dca_score_changes,
        ),
    }
    for label, (pearson, pearson_p, spearman, spearman_p) in correlations.items():
        print(
            f"Korelace shody s DCA Hamiltonianem ({label}): "
            f"Pearson {_format_correlation(pearson, pearson_p)}; "
            f"Spearman {_format_correlation(spearman, spearman_p)}"
        )
    print("DCA Hamiltonian je energetické skóre landscape, nikoli míra entropie.")

    sequence_details = [[record.id, record.description] for record in records]

    def pearson_label(identity: np.ndarray, scores: np.ndarray) -> str:
        pearson, _, _, _ = _correlation_coefficients(identity, scores)
        if pearson is None or not np.isfinite(pearson):
            return "Pearson r=nedefinováno"
        return f"Pearson r={pearson:.3f}"

    plot_path = Path(plot_output_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    from plotly.subplots import make_subplots

    def add_highlighted_trace(
        figure,
        x: np.ndarray,
        y: np.ndarray,
        row: Optional[int],
        column: Optional[int],
        base_name: str,
        base_color: str,
        hovertemplate: str,
        added_name: str = "Přidané sekvence",
    ) -> None:
        base_indices = [
            index for index in range(len(records)) if index not in added_index_set
        ]
        added_indices = [
            index for index in range(len(records)) if index in added_index_set
        ]
        if base_indices:
            base_x = x[np.asarray(base_indices)]
            base_y = y[np.asarray(base_indices)]
            trace = go.Scattergl(
                    x=base_x,
                    y=base_y,
                    mode="markers",
                    name=(
                        f"{base_name} "
                        f"({pearson_label(base_x, base_y)})"
                    ),
                    marker=dict(
                        color=base_color,
                        size=6,
                        opacity=0.55,
                        line=dict(width=0.5, color="white"),
                    ),
                    customdata=[sequence_details[index] for index in base_indices],
                    hovertemplate=hovertemplate,
            )
            if row is None or column is None:
                figure.add_trace(trace)
            else:
                figure.add_trace(trace, row=row, col=column)
        if added_indices:
            added_x = x[np.asarray(added_indices)]
            added_y = y[np.asarray(added_indices)]
            trace = go.Scattergl(
                    x=added_x,
                    y=added_y,
                    mode="markers",
                    name=(
                        f"{added_name} "
                        f"({pearson_label(added_x, added_y)})"
                    ),
                    marker=dict(
                        color="#ff3030",
                        size=13,
                        opacity=0.95,
                        line=dict(width=1.0, color="white"),
                    ),
                    customdata=[sequence_details[index] for index in added_indices],
                    hovertemplate=hovertemplate,
            )
            if row is None or column is None:
                figure.add_trace(trace)
            else:
                figure.add_trace(trace, row=row, col=column)

    original_plot_path = plot_path.with_name("step15_original.html")
    original_figure = go.Figure()
    add_highlighted_trace(
        original_figure,
        identity_percentages,
        original_dca_scores,
        row=None,
        column=None,
        base_name="Ostatní sekvence",
        base_color="#1f77b4",
        hovertemplate=(
            "<b>%{customdata[1]}</b><br>"
            "ID: %{customdata[0]}<br>"
            "Shoda finální rekonstrukce s originálem: %{x:.2f} %<br>"
            "Původní DCA Hamiltonian: %{y:.4f}<extra></extra>"
        ),
    )
    original_figure.update_layout(
        title="Původní DCA skóre",
        template="plotly_white",
        height=620,
        width=1000,
        hovermode="closest",
        showlegend=True,
        margin=dict(l=65, r=35, t=100, b=65),
        xaxis_title="Shoda sekvence s originálem (%)",
        yaxis_title="DCA Hamiltonian (nejbližší bod landscape)",
    )
    original_figure.write_html(str(original_plot_path), include_plotlyjs="directory")

    iteration_plot_paths = [original_plot_path]
    for iteration_data in iteration_plot_data:
        iteration_number = iteration_data["iteration"]
        identity_to_original = iteration_data["identity_percent"]
        identity_to_previous = iteration_data["identity_to_previous_percent"]
        pass_plot_path = plot_path.with_name(f"step15_pass_{iteration_number:02d}.html")

        figure = make_subplots(
            rows=1,
            cols=3,
            shared_xaxes=False,
            subplot_titles=(
                "DCA rekonstrukce",
                "Změna oproti originálu",
                "Změna oproti předchozí rekonstrukci",
            ),
            horizontal_spacing=0.06,
        )
        add_highlighted_trace(
            figure,
            identity_to_original,
            iteration_data["reconstructed_dca_scores"],
            row=1,
            column=1,
            base_name=f"Rekonstrukce {iteration_number}",
            base_color="#ff7f0e",
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "ID: %{customdata[0]}<br>"
                "Shoda s originálem: %{x:.2f} %<br>"
                "DCA Hamiltonian: %{y:.4f}<extra></extra>"
            ),
        )
        add_highlighted_trace(
            figure,
            identity_to_original,
            iteration_data["dca_score_changes"],
            row=1,
            column=2,
            base_name=f"Změna oproti originálu {iteration_number}",
            base_color="#7b2cbf",
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "ID: %{customdata[0]}<br>"
                "Shoda s originálem: %{x:.2f} %<br>"
                "Změna proti originálu: %{y:.4f}<extra></extra>"
            ),
        )
        previous_label = "originálu" if iteration_number == 1 else f"průchodu {iteration_number - 1}"
        add_highlighted_trace(
            figure,
            identity_to_previous,
            iteration_data["dca_change_from_previous"],
            row=1,
            column=3,
            base_name=f"Změna proti předchozímu {iteration_number}",
            base_color="#7b2cbf",
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "ID: %{customdata[0]}<br>"
                f"Shoda s předchozím {previous_label}: "
                "%{x:.2f} %<br>"
                f"Změna proti předchozímu {previous_label}: "
                "%{y:.4f}<extra></extra>"
            ),
        )
        figure.add_hline(y=0, line_dash="dash", line_color="#666", row=1, col=2)
        figure.add_hline(y=0, line_dash="dash", line_color="#666", row=1, col=3)
        figure.update_layout(
            title=f"Rekonstrukce {iteration_number}",
            template="plotly_white",
            height=620,
            width=1500,
            hovermode="closest",
            showlegend=True,
            margin=dict(l=65, r=35, t=100, b=65),
        )
        for column in range(1, 4):
            figure.update_xaxes(title_text="Shoda sekvence (%)", row=1, col=column)
        figure.update_yaxes(
            title_text="DCA Hamiltonian",
            row=1,
            col=1,
        )
        figure.update_yaxes(
            title_text="Změna proti originálu",
            row=1,
            col=2,
        )
        figure.update_yaxes(
            title_text="Změna proti předchozí rekonstrukci",
            row=1,
            col=3,
        )
        figure.write_html(str(pass_plot_path), include_plotlyjs="directory")
        iteration_plot_paths.append(pass_plot_path)

    print(f"Detailní výsledky uloženy do: {csv_path}")
    print(f"Průběh jednotlivých průchodů uložen do: {iteration_csv_path}")
    print(f"Graf původního DCA skóre uložen do: {original_plot_path}")
    print(
        f"Odkazy grafů průchodů uloženy: {len(iteration_plot_paths) - 1} "
        f"(každý odkaz obsahuje 3 grafy)."
    )
    print(
        "Názvy odkazů: step15_original.html a step15_pass_01.html,"
        " step15_pass_02.html atd."
    )


def step_16_evaluate_dca_residue_scores(
    dca_pickle_path: str,
    dca_model_path: str,
    vae_model,
    sequence: Optional[Union[str, list[str]]] = None,
    csv_output_path: str = "dca_residue_scores.csv",
    plot_output_path: str = "dca_residue_scores.html",
) -> None:
    """Compare per-residue DCA contributions for one or more sequence reconstructions."""
    if isinstance(sequence, list):
        if not sequence:
            raise ValueError("Seznam vybraných sekvencí pro krok 16 nesmí být prázdný.")
        payload = _load_original_landscape_payload(dca_pickle_path)
        records = _landscape_training_records(payload)
        selected_indices = [
            _resolve_sequence_index(records, selector) for selector in sequence
        ]
        if len(set(selected_indices)) != len(selected_indices):
            raise ValueError("Vybrané sekvence pro krok 16 obsahují duplicity.")
        csv_path = Path(csv_output_path)
        plot_path = Path(plot_output_path)
        for index in selected_indices:
            record = records[index]
            safe_id = "".join(
                character if character.isalnum() or character in "-_." else "_"
                for character in record.id
            )
            step_16_evaluate_dca_residue_scores(
                dca_pickle_path,
                dca_model_path,
                vae_model,
                sequence=record.id,
                csv_output_path=str(
                    csv_path.with_name(
                        f"{csv_path.stem}__sequence_{index}_{safe_id}{csv_path.suffix}"
                    )
                ),
                plot_output_path=str(
                    plot_path.with_name(
                        f"{plot_path.stem}__sequence_{index}_{safe_id}{plot_path.suffix}"
                    )
                ),
            )
        return

    print_header("Krok 16: DCA skóre jednotlivých pozic")
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots

    payload = _load_original_landscape_payload(dca_pickle_path)
    records = _landscape_training_records(payload)
    selected_index = _resolve_sequence_index(records, sequence or "0")
    record = records[selected_index]
    original_sequence = str(record.seq).upper()
    encoded_sequence = _encode_sequence_batch([original_sequence], [record.id])
    latent, _, _ = vae_model.encoder.predict(
        encoded_sequence.reshape(1, -1),
        verbose=0,
    )
    if (
        latent.ndim != 2
        or latent.shape[0] != 1
        or latent.shape[1] < 2
        or not np.isfinite(latent).all()
    ):
        raise ValueError("VAE encoder nevrátil platné souřadnice vybrané sekvence.")
    decoder_probabilities = vae_model.decoder.predict(latent, verbose=0)
    if (
        decoder_probabilities.ndim != 3
        or decoder_probabilities.shape[0] != 1
        or decoder_probabilities.shape[1] != 23
        or decoder_probabilities.shape[2] != len(original_sequence)
        or not np.isfinite(decoder_probabilities).all()
        or np.any(decoder_probabilities < 0)
        or not np.allclose(decoder_probabilities.sum(axis=1), 1.0, atol=1e-4)
    ):
        raise ValueError("VAE decoder nevrátil platné pravděpodobnosti aminokyselin.")

    amino_acids_by_code = {
        code: amino_acid
        for amino_acid, code in seq_code.items()
        if isinstance(code, int)
    }
    reconstructed_sequence = "".join(
        amino_acids_by_code[code]
        for code in np.argmax(decoder_probabilities[0], axis=0)
    )
    dca_model = _load_trained_dca_model(dca_model_path)
    original_fields, original_pairs, original_scores = _dca_residue_contributions(
        original_sequence,
        dca_model,
    )
    reconstructed_fields, reconstructed_pairs, reconstructed_scores = (
        _dca_residue_contributions(reconstructed_sequence, dca_model)
    )
    score_changes = reconstructed_scores - original_scores
    identity = _sequence_identity_percent(original_sequence, reconstructed_sequence)

    csv_path = Path(csv_output_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sequence_id",
        "sequence_position",
        "original_residue",
        "reconstructed_residue",
        "original_local_field_contribution",
        "original_pairwise_contribution",
        "original_dca_contribution",
        "reconstructed_local_field_contribution",
        "reconstructed_pairwise_contribution",
        "reconstructed_dca_contribution",
        "dca_contribution_change",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        for position in range(len(original_sequence)):
            writer.writerow(
                {
                    "sequence_id": record.id,
                    "sequence_position": position + 1,
                    "original_residue": original_sequence[position],
                    "reconstructed_residue": reconstructed_sequence[position],
                    "original_local_field_contribution": f"{original_fields[position]:.8f}",
                    "original_pairwise_contribution": f"{original_pairs[position]:.8f}",
                    "original_dca_contribution": f"{original_scores[position]:.8f}",
                    "reconstructed_local_field_contribution": f"{reconstructed_fields[position]:.8f}",
                    "reconstructed_pairwise_contribution": f"{reconstructed_pairs[position]:.8f}",
                    "reconstructed_dca_contribution": f"{reconstructed_scores[position]:.8f}",
                    "dca_contribution_change": f"{score_changes[position]:.8f}",
                }
            )

    positions = np.arange(1, len(original_sequence) + 1)
    score_limit = max(
        float(np.max(np.abs(np.concatenate((original_scores, reconstructed_scores))))),
        np.finfo(np.float64).eps,
    )
    change_limit = max(float(np.max(np.abs(score_changes))), np.finfo(np.float64).eps)
    hoverdata = [
        [
            original_sequence[position],
            reconstructed_sequence[position],
            original_fields[position],
            original_pairs[position],
            original_scores[position],
            reconstructed_fields[position],
            reconstructed_pairs[position],
            reconstructed_scores[position],
            score_changes[position],
        ]
        for position in range(len(original_sequence))
    ]
    figure = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "Původní sekvence",
            "Rekonstruovaná sekvence",
            "Změna příspěvku (rekonstrukce − původní)",
        ),
    )
    heatmap_rows = (
        (original_scores, "coloraxis", "Původní příspěvek"),
        (reconstructed_scores, "coloraxis", "Rekonstruovaný příspěvek"),
        (score_changes, "coloraxis2", "Změna příspěvku"),
    )
    hovertemplate = (
        "Pozice: %{x}<br>"
        "Původní aminokyselina: %{customdata[0]}<br>"
        "Rekonstruovaná aminokyselina: %{customdata[1]}<br>"
        "Původní příspěvek pole: %{customdata[2]:.4f}<br>"
        "Původní párový příspěvek: %{customdata[3]:.4f}<br>"
        "Původní celkový příspěvek: %{customdata[4]:.4f}<br>"
        "Rekonstruovaný příspěvek pole: %{customdata[5]:.4f}<br>"
        "Rekonstruovaný párový příspěvek: %{customdata[6]:.4f}<br>"
        "Rekonstruovaný celkový příspěvek: %{customdata[7]:.4f}<br>"
        "Změna: %{customdata[8]:.4f}<extra></extra>"
    )
    for row, (scores, coloraxis, label) in enumerate(heatmap_rows, start=1):
        figure.add_trace(
            go.Heatmap(
                x=positions,
                y=[label],
                z=[scores],
                customdata=[hoverdata],
                coloraxis=coloraxis,
                hovertemplate=hovertemplate,
                showscale=False,
            ),
            row=row,
            col=1,
        )
    figure.update_layout(
        title=(
            f"DCA příspěvky po pozicích: {record.id} "
            f"(shoda rekonstrukce {identity:.2f} %)"
        ),
        template="plotly_white",
        height=650,
        width=1350,
        margin=dict(l=65, r=145, t=105, b=65),
        coloraxis=dict(
            colorscale="RdBu_r",
            cmin=-score_limit,
            cmax=score_limit,
            colorbar=dict(title="DCA skóre", x=1.02, len=0.62, y=0.69),
        ),
        coloraxis2=dict(
            colorscale="RdBu_r",
            cmin=-change_limit,
            cmax=change_limit,
            colorbar=dict(title="Změna", x=1.02, len=0.24, y=0.12),
        ),
    )
    figure.update_yaxes(showticklabels=False)
    figure.update_xaxes(
        title_text="Pozice v sekvenci (číslování od 1)",
        dtick=max(1, len(original_sequence) // 25),
        row=3,
        col=1,
    )
    plot_path = Path(plot_output_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(str(plot_path), include_plotlyjs=True)

    print(f"Sekvence: {record.description}")
    print(f"Shoda původní a rekonstruované sekvence: {identity:.2f} %")
    print(
        "DCA Hamiltonian (součet příspěvků): "
        f"původní {original_scores.sum():.4f}; "
        f"rekonstruovaný {reconstructed_scores.sum():.4f}; "
        f"změna {score_changes.sum():.4f}"
    )
    print(
        "Párové vazby jsou pro zobrazení rozděleny napůl mezi obě pozice; "
        "jejich součet spolu s lokálními poli odpovídá DCA Hamiltonianu."
    )
    print("DCA Hamiltonian je modelové skóre, nikoli samostatné skóre fitness.")
    print(f"Skóre po pozicích uložena do: {csv_path}")
    print(f"Interaktivní mapa skóre uložena do: {plot_path}")


def step_17_create_model_with_added_sequences(
    model_path: str,
    dca_pickle_path: str,
    combined_fasta_path: str,
    vae_model: VAE,
    model_copy_name: str = "model_with_added_sequences",
) -> tuple[str, str, str, list[str]]:
    """Create a separate model bundle containing the original and added aligned sequences."""
    print_header("Krok 17: vytvoření modelové kopie s přidanými sekvencemi")

    source_model = Path(model_path).expanduser().resolve()
    landscape_path = Path(dca_pickle_path).expanduser().resolve()
    combined_fasta = Path(combined_fasta_path).expanduser().resolve()
    if not source_model.is_dir():
        raise NotADirectoryError(f"Složka natrénovaného modelu nebyla nalezena: {source_model}")
    if not landscape_path.is_file():
        raise FileNotFoundError(f"Hamiltonova mapa nebyla nalezena: {landscape_path}")
    if not combined_fasta.is_file():
        raise FileNotFoundError(f"Vstupní kombinovaný FASTA soubor nebyl nalezen: {combined_fasta}")

    copy_name = Path(model_copy_name)
    if copy_name.is_absolute() or len(copy_name.parts) != 1 or copy_name.name in ("", ".", ".."):
        raise ValueError("model_copy_name musí být název jedné podsložky.")
    target_model = source_model / copy_name
    if target_model.exists():
        raise FileExistsError(
            f"Cílová složka již existuje: {target_model}. Zvolte jiný název kopie."
        )

    payload = _load_original_landscape_payload(str(landscape_path))
    original_records = _landscape_training_records(payload)
    combined_records = list(SeqIO.parse(str(combined_fasta), "fasta"))
    if not combined_records:
        raise ValueError(f"Vstupní FASTA neobsahuje žádné sekvence: {combined_fasta}")

    original_by_id = {}
    for record in original_records:
        if record.id in original_by_id:
            raise ValueError(
                f"Původní trénovací FASTA obsahuje duplicitní ID '{record.id}'."
            )
        original_by_id[record.id] = str(record.seq).upper()

    combined_by_id = {}
    for record in combined_records:
        if record.id in combined_by_id:
            raise ValueError(
                f"Kombinovaný FASTA obsahuje duplicitní ID '{record.id}'. "
                "Každý záznam musí mít jedinečné ID."
            )
        combined_by_id[record.id] = str(record.seq).upper()

    missing_ids = sorted(set(original_by_id) - set(combined_by_id))
    if missing_ids:
        raise ValueError(
            "Kombinovaný FASTA neobsahuje všechny původní trénovací sekvence. "
            f"Chybějící ID (prvních 10): {missing_ids[:10]}"
        )
    changed_ids = sorted(
        sequence_id
        for sequence_id, sequence in original_by_id.items()
        if combined_by_id[sequence_id] != sequence
    )
    if changed_ids:
        raise ValueError(
            "Sekvence původních ID se liší od sekvencí v uloženém modelu. "
            f"Změněná ID (prvních 10): {changed_ids[:10]}"
        )

    added_records = [
        record for record in combined_records if record.id not in original_by_id
    ]
    if not added_records:
        raise ValueError("Kombinovaný FASTA neobsahuje žádné nové sekvence.")

    sequence_length = payload[2]
    if not isinstance(sequence_length, int) or sequence_length <= 0:
        raise ValueError("Landscape neobsahuje platnou délku trénovacích sekvencí.")
    input_shape = vae_model.encoder.input_shape
    if isinstance(input_shape, list) or (
        input_shape[-1] is not None and input_shape[-1] != 23 * sequence_length
    ):
        raise ValueError(
            "VAE model neodpovídá délce sekvencí v Hamiltonově mapě "
            f"({sequence_length} pozic)."
        )

    for record in combined_records:
        sequence = str(record.seq).upper()
        if len(sequence) != sequence_length:
            raise ValueError(
                f"Sekvence '{record.id}' má délku {len(sequence)}, "
                f"očekáváno {sequence_length}."
            )
        unsupported = sorted(set(sequence) - set(seq_code))
        if unsupported:
            raise ValueError(
                f"Sekvence '{record.id}' obsahuje nepodporované znaky: "
                f"{''.join(unsupported)}."
            )

    added_sequence_names = [record.description for record in added_records]
    combined_fasta_output = "training_sequences_with_added.fasta"
    landscape_output = "latent_generative_landscape.pkl"
    names_output = "added_sequence_names.txt"

    with tempfile.TemporaryDirectory(
        prefix=f".{copy_name.name}.", dir=str(source_model)
    ) as temporary_directory:
        staging_model = Path(temporary_directory)
        if (source_model / "saved_model.pb").is_file():
            for filename in ("saved_model.pb", "keras_metadata.pb", "fingerprint.pb"):
                source_file = source_model / filename
                if source_file.is_file():
                    shutil.copy2(source_file, staging_model / filename)
            for directory_name in ("assets", "assets.extra", "variables"):
                source_directory = source_model / directory_name
                if source_directory.is_dir():
                    shutil.copytree(source_directory, staging_model / directory_name)
        else:
            for item in source_model.iterdir():
                if item.resolve() == staging_model.resolve():
                    continue
                if item.name in {"latent_generative_landscape.pkl", "temp_landscape.fasta"}:
                    continue
                if item.suffix.lower() in {".png", ".html", ".csv"}:
                    continue
                target_item = staging_model / item.name
                if item.is_dir():
                    shutil.copytree(item, target_item)
                else:
                    shutil.copy2(item, target_item)

        fasta_output_path = staging_model / combined_fasta_output
        shutil.copy2(combined_fasta, fasta_output_path)

        augmented_payload = list(payload)
        augmented_payload[0] = str(target_model)
        augmented_payload[4] = base64.b64encode(combined_fasta.read_bytes())
        with bz2.BZ2File(staging_model / landscape_output, "wb") as file_handle:
            pickle.dump(augmented_payload, file_handle)

        (staging_model / names_output).write_text(
            "\n".join(added_sequence_names) + "\n",
            encoding="utf-8",
        )
        shutil.move(str(staging_model), str(target_model))

    new_fasta_path = str(target_model / combined_fasta_output)
    new_landscape_path = str(target_model / landscape_output)
    print(f"Nová kopie modelu: {target_model}")
    print(f"Kombinovaný FASTA: {new_fasta_path}")
    print(f"Rozšířená Hamiltonova mapa: {new_landscape_path}")
    print(f"Počet přidaných sekvencí: {len(added_sequence_names)}")
    print(f"Názvy přidaných sekvencí: {target_model / names_output}")
    return (
        str(target_model),
        new_fasta_path,
        new_landscape_path,
        added_sequence_names,
    )


def run_steps(
    steps: list[int],
    fasta_path: str = DEFAULT_FASTA,
    model_path: str = "trained_vae_manual",
    epochs: int = 1000,
    batch_size: int = 16,
    dca_pickle_path: Optional[str] = None,
    dca_model_path: Optional[str] = None,
    sequence: Optional[str] = None,
    similarity_threshold: Optional[float] = None,
    three_dimensional: bool = False,
    reconstruction_iterations: Optional[int] = None,
    stop_reconstruction_when_stable: bool = False,
    stability_identity_percent: float = 99.0,
    max_changed_sequences_percent: float = 1.0,
    added_sequences_names: Optional[Union[str, list[str]]] = None,
) -> None:
    """Run selected steps directly from Python, without command-line parsing."""
    trained_model: Optional[VAE] = None
    trained_dca_path = dca_model_path or str(Path(model_path).parent / "trained_dca_manual.pkl")
    for step_num in steps:
        if step_num == 1:
            trained_model = step_1_load_existing_model_and_plot(
                model_path,
                fasta_path,
                str(Path(model_path) / "loaded_model_latent.png"),
            )
        elif step_num == 2:
            step_2_inspect_fasta(fasta_path)
        elif step_num == 3:
            step_3_preview_sequences(fasta_path, limit=2)
        elif step_num == 4:
            step_4_encode_one_sequence(fasta_path, index=0)
        elif step_num == 5:
            step_5_build_model(fasta_path)
        elif step_num == 6:
            step_6_make_dataset(fasta_path, batch_size=4)
        elif step_num == 7:
            trained_model = step_7_train_full_model(
                fasta_path,
                model_out=model_path,
                epochs=epochs,
                batch_size=batch_size,
            )
        elif step_num == 8:
            step_8_train_dca_model(fasta_path, model_out=trained_dca_path)
        elif step_num == 9:
            landscape_path = dca_pickle_path or str(Path(model_path) / "latent_generative_landscape.pkl")
            step_9_generate_hamiltonian_map(
                model_path,
                fasta_path,
                output_path=landscape_path,
                dca_model_path=trained_dca_path,
            )
        elif step_num == 10:
            step_10_plot_latent_space(
                model_path, fasta_path, str(Path(model_path) / "latent_scatter.png")
            )
        elif step_num == 11:
            step_11_plot_decoder_grid(
                model_path, str(Path(model_path) / "latent_decoder_map.png")
            )
        elif step_num == 12:
            landscape_path = dca_pickle_path or str(Path(model_path) / "latent_generative_landscape.pkl")
            step_12_plot_dca_model(
                landscape_path,
                str(Path(model_path) / "dca_map.png"),
            )
        elif step_num == 13:
            landscape_path = dca_pickle_path or str(Path(model_path) / "latent_generative_landscape.pkl")
            step_13_plot_dca_3d(landscape_path, str(Path(model_path) / "dca_3d.html"))
        elif step_num == 14:
            landscape_path = dca_pickle_path or str(Path(model_path) / "latent_generative_landscape.pkl")
            if trained_model is None:
                trained_model = tf.keras.models.load_model(model_path, compile=False)
            step_14_plot_dca_sequences(
                landscape_path,
                trained_model,
                str(Path(model_path) / "dca_sequences.html"),
                sequence=sequence,
                similarity_threshold=similarity_threshold,
                three_dimensional=three_dimensional,
            )
        elif step_num == 15:
            landscape_path = dca_pickle_path or str(Path(model_path) / "latent_generative_landscape.pkl")
            if trained_model is None:
                trained_model = tf.keras.models.load_model(model_path, compile=False)
            step_15_evaluate_dca_reconstruction(
                landscape_path,
                trained_model,
                str(Path(model_path) / "dca_reconstruction_report.csv"),
                str(Path(model_path) / "dca_reconstruction_correlation.html"),
                reconstruction_iterations=reconstruction_iterations,
                stop_when_stable=stop_reconstruction_when_stable,
                stability_identity_percent=stability_identity_percent,
                max_changed_sequences_percent=max_changed_sequences_percent,
                added_sequences_names=added_sequences_names,
            )
        elif step_num == 16:
            landscape_path = dca_pickle_path or str(Path(model_path) / "latent_generative_landscape.pkl")
            if trained_model is None:
                trained_model = tf.keras.models.load_model(model_path, compile=False)
            if not Path(trained_dca_path).is_file():
                raise FileNotFoundError(
                    f"Natrénovaný DCA model nebyl nalezen: {trained_dca_path}. "
                    "Nejprve spusť krok 8 nebo nastav dca_model_path."
                )
            step_16_evaluate_dca_residue_scores(
                landscape_path,
                trained_dca_path,
                trained_model,
                sequence=sequence,
                csv_output_path=str(Path(model_path) / "dca_residue_scores.csv"),
                plot_output_path=str(Path(model_path) / "dca_residue_scores.html"),
            )
        else:
            raise ValueError(
                f"Neplatný krok {step_num}. Povolené kroky jsou 1 až 16."
            )


def run_all_steps(
    path: str,
    model_out: str = "trained_vae_manual",
    epochs: int = 1000,
    batch_size: int = 16,
    dca_model_out: Optional[str] = None,
) -> None:
    """Run the complete workflow, including original Hamiltonian visualizations."""
    run_steps(
        list(range(1, 17)),
        fasta_path=path,
        model_path=model_out,
        epochs=epochs,
        batch_size=batch_size,
        dca_model_path=dca_model_out,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Learn LGL-VAE step-by-step")
    parser.add_argument("--path", default=DEFAULT_FASTA, help="Cesta k FASTA souboru")
    parser.add_argument(
        "--step",
        nargs="+",
        default=["0"],
        help="Kroky ke spuštění, např. 1 2 3 4 nebo 1,2,3,4 nebo all (1–16)",
    )
    parser.add_argument(
        "--model-out",
        default="trained_vae_manual",
        help="Výstupní cesta pro uložení modelu po tréninku",
    )
    parser.add_argument("--epochs", type=int, default=1000, help="Počet epoch pro trénink (výchozí: 1000)")
    parser.add_argument("--batch-size", type=int, default=16, help="Velikost batch_size pro trénink (výchozí: 16)")
    parser.add_argument(
        "--dca-model-out",
        default=None,
        help="Cesta pro uložení/načtení natrénovaného DCA modelu (výchozí: vedle modelu VAE)",
    )
    parser.add_argument("--dca-pkl", default=None, help="Volitelná cesta k latent_generative_landscape.pkl")
    parser.add_argument(
        "--sequence",
        default=None,
        help="Pro kroky 14/16: ID/hlavička FASTA sekvence nebo její index od nuly",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=None,
        help="Pro krok 14: počáteční práh slideru podobnosti (0–100 %%)",
    )
    parser.add_argument(
        "--three-dimensional",
        action="store_true",
        help="Pro krok 14: vykreslit DCA mapu se sekvencemi ve 3D",
    )
    parser.add_argument(
        "--reconstruction-iterations",
        type=int,
        default=None,
        help="Pro krok 15: maximální počet rekonstrukcí (výchozí: 1, nebo 10 při automatickém zastavení)",
    )
    parser.add_argument(
        "--stop-reconstruction-when-stable",
        action="store_true",
        help="Pro krok 15: zastavit při dosažení zadané podmínky stability",
    )
    parser.add_argument(
        "--stability-identity-percent",
        type=float,
        default=99.0,
        help="Pro krok 15: zastavit při shodě s předchozím vstupem alespoň tolik procent (výchozí: 99%%)",
    )
    parser.add_argument(
        "--max-changed-sequences-percent",
        type=float,
        default=1.0,
        help="Pro krok 15: alternativně zastavit, když se mění nejvýše tolik procent sekvencí (výchozí: 1%%)",
    )
    parser.add_argument(
        "--added-sequence-names",
        nargs="+",
        default=None,
        help="Pro krok 15: ID nebo celá hlavička přidaných sekvencí",
    )
    args = parser.parse_args()

    if not Path(args.path).exists():
        raise FileNotFoundError(f"Soubor nebyl nalezen: {args.path}")

    steps = parse_steps(args.step)
    if not steps:
        print("Vyber krok: 1 až 16 nebo all")
        return

    run_steps(
        [step for step in steps if step != 0],
        fasta_path=args.path,
        model_path=args.model_out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        dca_pickle_path=args.dca_pkl,
        dca_model_path=args.dca_model_out,
        sequence=args.sequence,
        similarity_threshold=args.similarity_threshold,
        three_dimensional=args.three_dimensional,
        reconstruction_iterations=args.reconstruction_iterations,
        stop_reconstruction_when_stable=args.stop_reconstruction_when_stable,
        stability_identity_percent=args.stability_identity_percent,
        max_changed_sequences_percent=args.max_changed_sequences_percent,
        added_sequences_names=args.added_sequence_names,
    )


if __name__ == "__main__":
    main()
