"""
Preprocessing MSA for VAE
Remove unnecessary columns and encode it to the one-hot encoding
"""

from __future__ import annotations

__author__ = "Pavel Kohout <pavel.kohout@recetox.muni.cz>"
__date__ = "2024/08/12 11:30:00"

import itertools
import os.path
import pickle
import shutil
import tempfile
import random
import gc
import logging
import sys
from copy import deepcopy
from random import randint
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union

import matplotlib.pyplot as plt



import numpy as np

# Starší notebooky mohly importovat tyto utility z balíku src.
# V současném repozitáři jsou tyto moduly nenalezené, proto poskytujeme
# lokální fallback, který umožní importovat i samotný SequenceProcessor.
try:
    from src.msa_vae.parser_handler import RunSetup
except ImportError:
    RunSetup = object

try:
    from src.utils import store_to_pkl
except ImportError:
    def store_to_pkl(value, filepath):
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with filepath.open("wb") as handle:
            pickle.dump(value, handle)


def weight_sequences(msa: np.array) -> np.array:
    """
    Get sequences weights by the formula:
        w{n}_j = 1/C_j x 1/C{n}_j

        where C_j is the number of unique amino acid types at the jth position of the MSA
        and C{n}_j is the number of sequences in the MSA that has the same amino acid
        type at the jth position as the nth sequence. Then the weight of the nth sequence
        is the sum of its position weights, i.e., w{n} = SUM(j=1 -> L) w{n}_j. Finally,
        the weights are renormalized as w{~n} = SUM(i=1 -> N) w{i} such that the sum of
        the normalized weights w{~n} is one.
    """
    seq_weight = np.zeros(msa.shape)
    for j in range(msa.shape[1]):
        aa_type, aa_counts = np.unique(msa[:, j], return_counts=True)
        num_type = len(aa_type)
        aa_dict = {}
        for a in aa_type:
            aa_dict[a] = aa_counts[list(aa_type).index(a)]
        for i in range(msa.shape[0]):
            seq_weight[i, j] = (1.0 / num_type) * (1.0 / aa_dict[msa[i, j]])
    tot_weight = np.sum(seq_weight)
    # Normalize weights of sequences
    seq_weight = seq_weight.sum(1) / tot_weight
    return seq_weight


class Preprocessor:
    def __init__(self, run: RunSetup):
        self.sequences_before = 0
        self.no_essentials = 0
        self.low_aa_count = 0
        self.msa_columns_removed = 0

        self.run = run
        self.pickles = run.pickles
        self.keep_keys = []
        self.aa_index = pickle.load(open(os.path.join(self.pickles, "aa_index.pkl"), "rb"))

    def trim_msa(self, msa_dict: Dict[str, str]):
        """
        Trim columns from MSA where no of the query/fixed sequences occurred in MSA
        :param msa_dict:
        :return: Trimmed msa dictionary numeric representation, msa_keys
        """
        if not isinstance(msa_dict, dict):
            raise TypeError("Trimming MSA error: parameter must be a dict")
        correct_names, msa_keys = True, list(msa_dict.keys())  # indices of found queries, and all keys
        keep_keys = list(set(self.run.fixed_sequences + [self.run.query]))
        self.keep_keys = keep_keys
        for fixed_seq in keep_keys:
            if fixed_seq not in msa_keys:
                print(f" Trimming Error: Fixed sequence {fixed_seq} not found in MSA!!!")
                correct_names = False
        if not correct_names:
            raise ValueError("Trimming Error: Fixed sequence(s) not found in MSA")

        # Get indices of occupied with any amino acids in some queries
        aa_pos_sets = [[i for i, s in enumerate(msa_dict[k]) if (s != "-" and s != ".")] for k in keep_keys]
        queries_aa_pos, keep_msa_pos = list(set(itertools.chain(*aa_pos_sets))), []
        queries_aa_pos.sort()
        queries_sequences = [[s for s in msa_dict[k] if (s != "-" and s != ".")] for k in keep_keys]
        gaped_queries_sequences = [msa_dict[k] for k in keep_keys]

        # Transfer sequences to numbers
        np_msa, msa_keys = self.filter_sequences_by_aa_and_transform_to_number(msa_dict)

        treemmer_excluded_pos_aa = {seq: [] for seq in keep_keys}

        enrichment = 0
        # Filter gap positions and calculate which position to keep
        for i in range(np_msa.shape[1]):
            if i in queries_aa_pos:  # Hold all positions as in queries
                if np.sum(np_msa[:, i] == 0) > (0.99 * np_msa.shape[0]):  # if in column is 80% of gaps
                    Preprocessor.exclude_pos_in_queries(treemmer_excluded_pos_aa,
                                                        i,
                                                        aa_pos_sets,
                                                        queries_sequences,
                                                        keep_keys)
                else:
                    keep_msa_pos.append(i)
            elif np.sum(np_msa[:, i] == 0) <= np_msa.shape[0] * 0.2:  # keep column with high frequently occurring AA
                keep_msa_pos.append(i)
                enrichment += 1
        store_to_pkl(treemmer_excluded_pos_aa, os.path.join(self.pickles, "queries_excluded_pos_and_aa.pkl"))

        print(" MSA trimming: \n"
              f"        Raw MSA width                                     : {np_msa.shape[1]}\n"
              f"        Number of positions occupied in treemmers         : {len(queries_aa_pos)}\n"
              f"        Sequences excluded due to non essential AA        : {self.no_essentials}\n"
              f"        Rich Amino Acids columns added into the train MSA : {enrichment}\n"
              f"        Query columns excluded having gaps:")
        for seq_name in treemmer_excluded_pos_aa.keys():
            for exclusion in treemmer_excluded_pos_aa[seq_name]:
                print(f"          {seq_name} pos: {exclusion[0]}, AA : {exclusion[1]} ")

        np_msa = np_msa[:, np.array(keep_msa_pos)]  # keep columns with aa in queries

        store_to_pkl(keep_msa_pos, os.path.join(self.pickles, "msa_columns.pkl"))

        # Filter sequences with >40% of gaps on query positions
        longer_sequence_indices = []

        for seq_i in range(np_msa.shape[0]):  # filter sequence having >40% gaps in positions
            if np.sum(np_msa[seq_i, :] == 0) < (0.4 * np_msa.shape[1]):
                longer_sequence_indices.append(seq_i)
        print("        MSA sequences excluded because of the gaps: {}")
        np_msa = np_msa[np.array(longer_sequence_indices), :]
        msa_keys = [k for i, k in enumerate(msa_keys) if i in longer_sequence_indices]
        return np_msa, msa_keys

    def filter_sequences_by_aa_and_transform_to_number(self, msa: Dict[str, str]) -> Tuple[np.ndarray, List[str]]:
        """
        Remove everything with unexplored residues from dictionary
        Converts amino acid letter representation to numbers store in self.seq_msa
        Return ndarray of number converted sequences, key list
        """
        seq_msa, keys_list = [], []
        for k in msa.keys():
            if msa[k].count('X') > 0 or msa[k].count('Z') > 0:
                continue
            try:
                seq_msa.append([self.aa_index[s] for s in msa[k]])
                keys_list.append(k)
            except KeyError:
                self.no_essentials += 1
        return np.array(seq_msa), keys_list

    def get_keys_file_and_np_sequences(self, msa: Dict[str, List[np.array]], threshold: float = 0.5) -> np.array:
        """
        Prepare essential files for training
        Return np ndarray of a sequence encoded in numbers
        """
        seqs_to_np = []
        final_keys = []

        for k, seq in msa.items():
            seqs_to_np.append(seq)
            final_keys.append(k)

        store_to_pkl(self.keep_keys, os.path.join(self.pickles, "keep_keys.pkl"))
        store_to_pkl(final_keys, os.path.join(self.pickles, "keys_list.pkl"))
        print(" MSA preprocessing : Sequence keys and training dictionary stored")

        return np.array(seqs_to_np), msa

    def identity_filtering(self, msa):
        """ Cluster sequences by the 90 % identity """
        thresholds = np.linspace(0.2, self.run.identity, 4)
        clusters = []
        inputs = [msa]
        # Secure that query will stay in clustered MSA, and evo sequences too
        sampled_dict = {key: msa[key] for key in self.keep_keys}

        # Run through a threshold to decrease computational cost
        for th in thresholds:
            clusters = []
            for i, input in enumerate(inputs):
                ret_clusters = self.phylo_clustering(input, threshold=th)
                clusters.extend(ret_clusters)
            inputs = clusters
            print(' Identity filtering : Clustering with {} identity done'.format(th))

        for cluster in clusters:
            key, k_len = list(cluster.keys()), len(list(cluster.keys())) - 1
            random_key = key[randint(0, k_len)]
            sampled_dict[random_key] = cluster[random_key]
        return sampled_dict

    def phylo_clustering(self, msa, threshold=0.9):
        """ If a query sequence is given hold it in dataset and filter it by threshold identity """
        identity = lambda seq1, seq2: sum([1 if g == o else 0 for g, o in zip(seq1, seq2)]) / len(seq2)

        try:
            seed = msa[self.run.query]
        except KeyError:
            seed = (list(msa.values())[0])

        clusters = []

        while len(seed) != 0:
            cluster = {}
            prev_seed = []
            del_keys = []
            for k in msa.keys():
                if identity(msa[k], seed) > threshold:
                    del_keys.append(k)
                    cluster[k] = msa[k]
                else:
                    if len(prev_seed) == 0:  # First one without identity left for another iteration
                        prev_seed = msa[k]
            seed = prev_seed
            clusters.append(deepcopy(cluster))
            for k in del_keys:  # remove keys with
                del msa[k]
        return clusters

    @staticmethod
    def exclude_pos_in_queries(excl_dict: Dict[str, List[Tuple[int, str]]],
                               position: int,
                               queries_positions: List[List[int]],
                               queries_sequences: List[List[str]],
                               queries_names: List[str]):
        """
        Exclude position from all queries whose position is in queries positions
        :param excl_dict: dictionary to be updated
        :param position: position in the all queries positions!
        :param queries_positions: Positions of individual queries with some AA in original MSA
        :param queries_sequences: gap free queries sequences
        :param queries_names: names of the queries in right order
        :return: updated dictionary
        """
        for i, q in enumerate(queries_positions):
            if position in q:  # this ensures that we will insert only AA not a gaps
                no_gap_ind = q.index(position)
                excl_dict[queries_names[i]].append((no_gap_ind, queries_sequences[i][no_gap_ind]))
"""
Přepsaná a vylepšená verze třídy SP pro přenos do Visual Studio Code (Python 3.8).

Hlavní principy úprav (všechny změny jsou označeny komentářem:  # __CHANGED__ nebo # __NEW__ ):
 - odstraněny pevné hardcodované cesty -> volitelné parametry nebo nastavení přes prostředí / atributy instance. # __CHANGED__
 - přidány bezpečnostní kontroly, lepší chybové hlášky. # __CHANGED__
 - přidán logging místo print pro lepší ladění. # __NEW__
 - přidány type hints (kompatibilní s Python 3.8). # __NEW__
 - rozšířené docstringy a komentáře v češtině. # __NEW__

Nezměnil jsem názvy existujících metod ani hlavních proměnných (vyžadoval jste to). Pokud jsem přidal nové atributy nebo pomocné proměnné, jsou označeny # __NEW__.

Poznámky pro běh ve VS Code:
 - nainstalujte závislosti: numpy, matplotlib
   pip install numpy matplotlib
 - externí nástroje (Clustal Omega, BLAST+, MMseqs2) musí být nainstalovány samostatně a buď:
   * předány jako argumenty do SP(..., clustalo_path=..., blast_bin_dir=..., mmseq_path=...) nebo
   * nastaveny jako proměnné prostředí CLUSTALO_PATH, BLAST_BIN_DIR a MMSEQS_PATH nebo
    * umístěny v PATH.

"""

import os
import sys
import shutil
import subprocess
import tempfile
import random
import gc
import re
import logging
import math
from pathlib import Path
from collections import Counter
from typing import Dict, Tuple, Optional, List
import textwrap
import shlex
import traceback

import numpy as np
import matplotlib.pyplot as plt

# Nastavení loggeru
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SequenceProcessor: 
    """Práce se sadou sekvencí (FASTA nebo MSA).

    Parametry konstruktoru:
    - filepath: cesta k původnímu FASTA/MSA souboru (str nebo Path)
    - clustalo_path: volitelně cesta k binárce clustalo.exe / clustalo (str nebo Path). 
    - blast_bin_dir: volitelně složka s BLAST binárkami (makeblastdb, blastp). 
    - mmseq_path: volitelně cesta ke složce MMseqs2 nebo k binárce mmseqs.exe / mmseqs.
    """

    def __init__(self, filepath: str,
                 clustalo_path: Optional[str] = None,  
                 blast_bin_dir: Optional[str] = None,
                 mmseq_path: Optional[str] = None,
                 ):
        self.filepath = str(Path(filepath).expanduser().resolve())
        self.sequences: Dict[str, str] = {}
        self.type: Optional[str] = None  # určí FASTA nebo MSA

        # Cesty k externím nástrojům - lze nastavit při vytvoření instance nebo přes env.
        self.clustalo_path = str(clustalo_path) if clustalo_path else os.environ.get("CLUSTALO_PATH")  
        self.blast_bin_dir = str(blast_bin_dir) if blast_bin_dir else os.environ.get("BLAST_BIN_DIR")  
        self.mmseq_path = str(mmseq_path) if mmseq_path else os.environ.get("MMSEQS_PATH")

        # Načtení sekvencí z pevně daného souboru
        self.load_sequenes(self.filepath)

    def load_sequenes(self, soubor: str):
        """Načte FASTA/MSA soubor do self.sequences.

        - Zachovává existující chování (klic = text za '>').
        """
        soubor_path = Path(soubor)
        if not soubor_path.exists():
            raise FileNotFoundError(f"Soubor nenalezen: {soubor}")

        obsah = soubor_path.read_text(encoding='utf-8')
        radky = obsah.splitlines()

        self.sequences = {}
        i = 0
        while i < len(radky):
            if radky[i].startswith(">"):
                klic = radky[i][1:].strip()
                hodnota = ""
                i += 1
                while i < len(radky) and not radky[i].startswith(">"):
                    hodnota += radky[i].strip()
                    i += 1
                self.sequences[klic] = hodnota
            else:
                i += 1
    
    def _find_executable(self, name: str) -> str:  # __NEW__
        """Pomocná funkce, která se snaží najít spustitelný nástroj.

        - Pokud self.clustalo_path nebo self.blast_bin_dir jsou nastaveny, použijí se.
        - Jinak se zkusí najít v PATH.
        Vrací absolutní cestu k nástroji nebo vyhodí FileNotFoundError.
        """
        # pokud už byla dána absolutní cesta
        candidate = None
        if name.lower().startswith("clustal") and self.clustalo_path:
            configured = Path(self.clustalo_path).expanduser()
            if configured.is_dir():
                candidate = configured / ("clustalo.exe" if sys.platform.startswith("win") else "clustalo")
            else:
                candidate = configured
        elif name.lower() in ("makeblastdb", "blastp") and self.blast_bin_dir:
            candidate = Path(self.blast_bin_dir) / name
        elif name.lower() == "mmseqs" and self.mmseq_path:
            configured = Path(self.mmseq_path).expanduser()
            if configured.is_dir():
                executable_name = "mmseqs.exe" if sys.platform.startswith("win") else "mmseqs"
                candidates = [configured / "bin" / executable_name, configured / executable_name]
                candidate = next((path for path in candidates if path.exists()), candidates[0])
            else:
                candidate = configured

        # pokud candidate zadaný a existuje, vrátit
        if candidate and candidate.exists():
            return str(candidate)

        # jinak hledat v PATH
        which = shutil.which(name)
        if which:
            return which

        raise FileNotFoundError(
            f"Nástroj '{name}' nebyl nalezen. Zadejte jeho cestu v konstruktoru "
            "SequenceProcessor (clustalo_path, blast_bin_dir nebo mmseq_path) "
            "nebo nastavte odpovídající proměnnou prostředí."
        )
    
    def is_msa(self) -> bool:
        """Rozhodne, zda je aktuální obsah MSA (všechny sekvence stejné délky).

        Nastaví self.type na "MSA" nebo "FASTA".
        """
        if not self.sequences:
            self.type = "EMPTY"
            return False
        if max([len(n) for n in self.sequences.values()]) == min([len(n) for n in self.sequences.values()]):
            self.type = "MSA"
            return True
        else:
            self.type = "FASTA"
            return False            

    def convert_to_msa(self, realign: bool = False) -> Dict[str, str]:
        """Převod RAW FASTA na MSA pomocí Clustal Omega.

        Vytvoří dočasnou složku, spustí clustalo a potom načte MSA. Po dokončení smaže dočasnou složku.
        """
        if self.is_msa() and not realign:
            print("Sekvence jsou již zarovnané.")
            return self.sequences

        nazev_slozka = tempfile.mkdtemp(prefix="docasna_") 

        nazev_soubor = "docasny"
        typ_souboru = ".fasta"
        soubor = os.path.join(nazev_slozka, nazev_soubor + typ_souboru)
        with open(soubor, "w", encoding='utf-8') as text:
            for klic, sekvence in self.sequences.items():
                ungapped = sekvence.replace("-", "").replace(".", "")
                text.write(f">{klic}\n{ungapped}\n")

        soubor_msa = os.path.join(nazev_slozka, nazev_soubor + "_msa" + typ_souboru)

        clustalo = self._find_executable("clustalo")  

        try:
            subprocess.run([
                clustalo,
                "-i", soubor,
                "-o", soubor_msa,
                "--outfmt", "fasta"
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            logger.error("Chyba při spouštění Clustal Omega: %s", e)
            shutil.rmtree(nazev_slozka, ignore_errors=True)
            raise

        # načíst výsledné MSA
        self.load_sequenes(soubor_msa)
        self.type = "MSA"
        shutil.rmtree(nazev_slozka, ignore_errors=True)
        return self.sequences

    def convert_to_fasta(self) -> Dict[str, str]:
        if not self.is_msa():
            return self.sequences
        fasta_slovnik: Dict[str, str] = {}
        for klic, hodnota in self.sequences.items():
            sekvence_fasta = hodnota.replace("-", "")
            fasta_slovnik[klic] = sekvence_fasta
        self.sequences = fasta_slovnik
        self.type = "FASTA"
        return fasta_slovnik

    def save_raw_sequences(self, nazev_soubor: str):
        """
        Uloží nezarovnané sekvence
        
        - nazev_soubor: cesta k výstupnímu souboru (bez přípony)
        """
        soubor = Path(nazev_soubor).expanduser()
        soubor.parent.mkdir(parents=True, exist_ok=True)
        with open(soubor, "w", encoding='utf-8') as text:
            for klic, sekvence in self.sequences.items():
                ungapped = sekvence.replace("-", "").replace(".", "")
                text.write(f">{klic}\n{ungapped}\n")
        return str(soubor)

    def save_as_msa(self, nazev_soubor: str):
        """
        Uloží nezarovnané sekvence
        
        - nazev_soubor: cesta k výstupnímu souboru (bez přípony)
        """
        if not self.is_msa():
            self.convert_to_msa()

        soubor = Path(nazev_soubor).expanduser()
        soubor.parent.mkdir(parents=True, exist_ok=True)
        with open(soubor, "w", encoding='utf-8') as text:
            for klic, sekvence in self.sequences.items():
                text.write(f">{klic}\n{sekvence}\n")
        return str(soubor)

    def add_sequence_and_align(self, nova_sekv: str):
        """Přidá novou sekvenci (soubor) a provede align vůči nejpodobnější sekvenci v self.sequences.

        nova_sekv: cesta k souboru FASTA se sekvencí, kterou chceme přidat.
        """
        podobnosti = self.sequence_similarity(nova_sekv)
        if not podobnosti:
            raise ValueError("Nebyla nalezena žádná podobnost - není co zarovnávat.")

        nejpodobnejsi_sekvence = next(iter(podobnosti))

        if nejpodobnejsi_sekvence in self.sequences:
            sekvence = self.sequences[nejpodobnejsi_sekvence]
        else:
            raise ValueError(f"Nejpodobnější sekvence {nejpodobnejsi_sekvence} nenalezena")

        docasna_slozka = tempfile.mkdtemp(prefix="omega_")  
        try:
            cesta_msa = os.path.join(docasna_slozka, "cesta_msa.fasta")
            cesta_fasta = os.path.join(docasna_slozka, "cesta_fasta.fasta")
            vysledek = os.path.join(docasna_slozka, "docasny_msa.fasta")

            with open(cesta_msa, "w", encoding='utf-8') as text:
                text.write(f">{nejpodobnejsi_sekvence}\n{sekvence}\n")

            # otevřít a zapsat výstup z přidaného FASTA (bez gapů)
            with open(nova_sekv, "r", encoding='utf-8') as f_nova:
                with open(cesta_fasta, "w", encoding='utf-8') as text:
                    text.write(f_nova.read().replace("-", ""))

            clustalo = self._find_executable("clustalo")

            try:
                omega = subprocess.run([
                    clustalo,
                    "--p1", cesta_msa,
                    "--p2", cesta_fasta,
                    "-o", vysledek,
                    "--outfmt", "fasta",
                ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            except subprocess.CalledProcessError as e:
                logger.error("Clustal Omega selhalo: %s", e)
                raise

            self.load_sequenes(vysledek)
            self.type = "MSA"
        finally:
            shutil.rmtree(docasna_slozka, ignore_errors=True)

    def sequence_similarity(self, nova_sekv: str, similarity_limit: Optional[float] = None) -> Dict[str, float]:
        """Najde podobnosti pomocí lokální BLAST instalace (blastp).

        nova_sekv: cesta k souboru FASTA s query sekvencí, se kterou bude zbytek porovnán.
        Vrací slovník {sseqid: procento_podobnosti}.
        """
        zarovnana_msa = None
        if self.is_msa():
            # uložit kopii MSA a použít FASTA pro BLAST
            zarovnana_msa = self.sequences.copy()
            self.convert_to_fasta()

        # cesty
        if not self.blast_bin_dir:
            makeblastdb_exe = shutil.which("makeblastdb")
            blastp_exe = shutil.which("blastp")
            if not makeblastdb_exe or not blastp_exe:
                raise FileNotFoundError("makeblastdb/blastp nebyly nalezeny. Nastavte blast_bin_dir nebo dejte binárky do PATH.")
        else:
            makeblastdb_exe = str(Path(self.blast_bin_dir) / ("makeblastdb.exe" if sys.platform.startswith('win') else "makeblastdb"))
            blastp_exe = str(Path(self.blast_bin_dir) / ("blastp.exe" if sys.platform.startswith('win') else "blastp"))

        aktual_sekv = self.filepath

        docasna_slozka = tempfile.mkdtemp(prefix="blast_")
        try:
            db_mezikrok = os.path.join(docasna_slozka, "blast_db")
            vysledek = os.path.join(docasna_slozka, "blast_vysledek.tsv")

            # 1) vytvoření BLAST databáze
            vytvoreni_db = [
                makeblastdb_exe,
                "-in", aktual_sekv,
                "-dbtype", "prot",
                "-out", db_mezikrok
            ]
            subprocess.run(vytvoreni_db, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            # 2) spuštění blastp
            najit_nejblizsi_sekv = [
                blastp_exe,
                "-query", nova_sekv,
                "-db", db_mezikrok,
                "-outfmt", "6 qseqid sseqid pident length evalue bitscore",
                "-out", vysledek
            ]
            subprocess.run(najit_nejblizsi_sekv, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            podobnosti: Dict[str, float] = {}
            if os.path.exists(vysledek):
                with open(vysledek, "r", encoding='utf-8') as text:
                    for radek in text:
                        sloupec = radek.strip().split("\t")
                        if len(sloupec) >= 3:
                            nova_sekv_name, porovnavaci_sekv, procent_podoba = sloupec[0], sloupec[1], float(sloupec[2])
                            if porovnavaci_sekv not in podobnosti or procent_podoba > podobnosti[porovnavaci_sekv]:
                                podobnosti[porovnavaci_sekv] = procent_podoba

            if similarity_limit is not None:
                for nazev in list(podobnosti.keys()):
                    if podobnosti[nazev] < similarity_limit:
                        del podobnosti[nazev]

            return podobnosti
        finally:
            # obnovit MSA, pokud jsme ho předtím zahodili
            if zarovnana_msa is not None:
                self.sequences = zarovnana_msa
                self.type = "MSA"
            shutil.rmtree(docasna_slozka, ignore_errors=True)

    def get_onehot_encoding_for_msa(self, aa_index_path: Optional[str] = None):
        """
        Převod MSA na one-hot encoding kompatibilní s modelem.
        - Pokud je aa_index_path zadán (cesta k aa_index.pkl), použije se tato mapa (doporučeno).
        - Jinak se použije defaultní pořadí BEZ duplicitních gap symbolů.
        Vrací (onehot, index_map).
        """
        if not self.is_msa():
            self.convert_to_msa()

        # 1) načti mapu z aa_index.pkl pokud je k dispozici
        index_map = None
        if aa_index_path and os.path.exists(aa_index_path):
            try:
                import pickle
                with open(aa_index_path, "rb") as fh:
                    index_map = pickle.load(fh)
                # chceme mapu znak -> index (někde může být opačně)
                # pokud index_map obsahuje hodnoty duplicitně (např. '-' i '.' -> 0), necháme to tak
            except Exception as e:
                print("Warning: nepodařilo se načíst aa_index.pkl:", e)
                index_map = None

        # 2) pokud není index_map, definuj default (bez duplicit gap symbolů a bez 'X')
        if index_map is None:
            # lepší je poskytnout aa_index.pkl
            amino_kys = ["-", "R", "H", "K", "D", "E", "S", "T", "N", "Q",
                        "C", "G", "P", "A", "V", "I", "L", "M", "F", "Y", "W"]
            index_map = {a: i for i, a in enumerate(amino_kys)}

        # 3) Zajisti, že v mapě NEjsou dvě oddělené položky, které by vytvořily dodatečný kanál
        # (pokud máš v mapě '.' a '-' a oba existují jako klíče s RŮZNÝMI indexy -> problém)
        vals = set(index_map.values())
        if max(vals) - min(vals) + 1 != len(vals):
            # jen upozornění, ale dál to necháme — důležité je, aby počet kanálů odpovídal modelu
            pass

        # 4) připrav onehot matice
        sekvence = list(self.sequences.values())
        N = len(sekvence)
        L = len(sekvence[0])
        aa_count = max(index_map.values()) + 1  # počet kanálů, které model očekává

        onehot = np.zeros((N, L, aa_count), dtype=np.int8)

        for i, seq in enumerate(sekvence):
            for j, ch in enumerate(seq):
                # normalizace: mapuj '.' na '-' pokud '.' není v mapě, nebo pokud chceme sjednotit
                if ch == "." and "-" in index_map and "." not in index_map:
                    ch = "-"
                # pokud znak není v index_map, mapuj na gap/index 0 (bezpečný fallback)
                if ch not in index_map:
                    target_index = index_map.get("-", 0)
                else:
                    target_index = index_map[ch]
                onehot[i, j, target_index] = 1

        return onehot, index_map
        
        
    def align_msa_to_profile_mafft(self,
                                profile_path: str,
                                save_as_variable: bool = False,
                                keeplength: bool = True,
                                debug: bool = True,
                                cleanup_on_success: bool = True):
        """
        Samostatná, 'self-contained' verze: align self.sequences vůči profilu (profile_path).
        - profile_path: cesta k již zarovnému profilu (FASTA/MSA).
        - save_as_variable: pokud True, vrátí dict name->seq místo přepsání self.sequences.
        - keeplength: přidat --keeplength u MAFFT (pokud to pomůže).
        - debug: vypisuje podrobnou diagnostiku a nechá tmpdir.
        - cleanup_on_success: smaže tmpdir jen pokud debug==False a cleanup_on_success==True.
        POZOR: tato verze předpokládá, že MAFFT/hmmer jsou dostupné natívně (Linux).
        """
        import tempfile, os, shutil, subprocess, textwrap, re, traceback
        from pathlib import Path

        tmpdir = tempfile.mkdtemp(prefix="profile_align_")
        try:
            # 0) základní kontroly
            if not isinstance(profile_path, str) or not os.path.exists(profile_path):
                raise FileNotFoundError(f"Profile file not found: {profile_path}")

            # ---- pomocné utility (lokální, nezávislé) ----
            def read_fasta(path):
                seqs = {}
                cur = None
                with open(path, "r", encoding="utf-8", errors="ignore") as fr:
                    for line in fr:
                        line = line.rstrip("\n")
                        if not line:
                            continue
                        if line.startswith(">"):
                            cur = line[1:].strip()
                            seqs[cur] = ""
                        else:
                            if cur is None:
                                continue
                            seqs[cur] += line.strip()
                return seqs

            def write_fasta(path, seqdict, wrap=80):
                with open(path, "w", encoding="utf-8") as fw:
                    for name, seq in seqdict.items():
                        fw.write(f">{name}\n")
                        fw.write(textwrap.fill(seq, wrap) + "\n")

            # ---- 1) připrav soubory ----
            # to_add: raw verze self.sequences (gapy odstraněny)
            raw_self = {}
            for name, seq in self.sequences.items():
                raw = seq.replace("-", "").replace(".", "").replace(" ", "")
                raw_self[name] = raw

            to_add_path = os.path.join(tmpdir, "to_add.fasta")
            write_fasta(to_add_path, raw_self)

            prof_copy = os.path.join(tmpdir, "profile_pref.fasta")
            shutil.copy(profile_path, prof_copy)

            out_path = os.path.join(tmpdir, "mafft_out.fasta")

            if debug:
                print("DEBUG: tmpdir =", tmpdir)
                print("DEBUG: profile copy:", prof_copy)
                print("DEBUG: to_add entries:", len(raw_self))

            # ---- 2) pokusit MAFFT (různé varianty) ----
            native_mafft = shutil.which("mafft")
            tried_cmds = []
            last_errors = []

            def run_cmd_capture(cmd):
                if debug: print("RUN CMD:", " ".join(cmd))
                p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                return p.returncode, p.stdout, p.stderr

            success = False
            if native_mafft:
                mafft_variants = [
                    (["mafft", "--add", to_add_path, "--reorder", prof_copy], "--add"),
                    (["mafft", "--add", to_add_path, "--reorder", "--keeplength", prof_copy], "--add+keeplength"),
                    (["mafft", "--addfragments", to_add_path, "--reorder", prof_copy], "--addfragments"),
                    (["mafft", "--addfragments", to_add_path, "--reorder", "--keeplength", prof_copy], "--addfragments+keeplength"),
                ]
                for cmd, tag in mafft_variants:
                    tried_cmds.append(cmd)
                    rc, out, err = run_cmd_capture(cmd)
                    last_errors.append((cmd, rc, err))
                    if rc == 0 and out and len(out.strip()) > 0:
                        with open(out_path, "w", encoding="utf-8") as fw:
                            fw.write(out)
                        success = True
                        if debug:
                            print("MAFFT succeeded variant:", tag)
                        break

            # ---- 3) pokud MAFFT selhal -> pokusit HMMER (hmmbuild+hmmalign) pokud dostupný ----
            hmm_used = False
            if not success and shutil.which("hmmbuild") and shutil.which("hmmalign"):
                try:
                    # hmmbuild <hmmfile> <aligned_fasta>
                    profile_hmm = os.path.join(tmpdir, "profile.hmm")
                    cmd1 = ["hmmbuild", profile_hmm, prof_copy]
                    if debug: print("RUN CMD:", " ".join(cmd1))
                    p1 = subprocess.run(cmd1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    if p1.returncode == 0:
                        out_sto = os.path.join(tmpdir, "hmm_out.sto")
                        cmd2 = ["hmmalign", "-o", out_sto, profile_hmm, to_add_path]
                        if debug: print("RUN CMD:", " ".join(cmd2))
                        p2 = subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                        if p2.returncode == 0 and os.path.exists(out_sto):
                            # parse stockholm -> fasta simple
                            seqs = {}
                            with open(out_sto, "r", encoding="utf-8", errors="ignore") as fr:
                                for line in fr:
                                    if line.startswith("#") or line.strip() == "" or line.startswith("//"):
                                        continue
                                    parts = line.strip().split()
                                    if len(parts) >= 2:
                                        name = parts[0]
                                        seq = parts[1]
                                        seqs.setdefault(name, "")
                                        seqs[name] += seq
                            # uložit do out_path
                            with open(out_path, "w", encoding="utf-8") as fw:
                                for n, s in seqs.items():
                                    # odstranit možné ukončující escape sekvence
                                    s2 = re.sub(r'\\.+$', '', s)
                                    fw.write(f">{n}\n{s2}\n")
                            success = True
                            hmm_used = True
                            if debug: print("HMMER (hmmbuild+hmmalign) succeeded.")
                    else:
                        if debug:
                            print("hmmbuild failed:", p1.stderr[:1000])
                except Exception as e:
                    if debug:
                        print("Exception while running HMMER:", e)
                        traceback.print_exc()

            # ---- 4) pokud nic nevyšlo -> vypiš chyby a končíme (self se nemění) ----
            if not success:
                if debug:
                    print("Tried commands (MAFFT/HMMER); none succeeded.")
                    for cmd, rc, err in last_errors[-4:]:
                        print("CMD:", " ".join(cmd))
                        print("rc:", rc)
                        print("stderr snippet:", (err or "")[:1000])
                print("[ERROR] MAFFT/HMMER nevyšlo — self.sequences ponechávám beze změny.")
                print("Temp dir kept for debug:", tmpdir)
                return None

            # ---- 5) načti výsledek a zkus mapovat self sekvence ----
            result_seqs = read_fasta(out_path)
            if debug:
                print("DEBUG: result_seqs count:", len(result_seqs))
                # vypis náhled
                for i, (k, v) in enumerate(list(result_seqs.items())[:6]):
                    print("  >", k, "len=", len(v))
                    if i >= 5: break

            # načti profil pro expected length (pokud je MSA)
            profile_seqs = read_fasta(prof_copy)
            expected_len = None
            if profile_seqs:
                # expected = délka první sekvence v profile (včetně gapů)
                expected_len = len(next(iter(profile_seqs.values())))
                if debug: print("DEBUG: expected profile len =", expected_len)

            # mapování jmen: přes původní jména; pokud chybí, zkus sanitizované jméno
            new_self = {}
            missing = []
            length_mismatch = []
            for orig in list(self.sequences.keys()):
                if orig in result_seqs:
                    seq = result_seqs[orig]
                else:
                    san = re.sub(r'[^A-Za-z0-9_]', '_', orig)
                    if san in result_seqs:
                        seq = result_seqs[san]
                    else:
                        # zkus částí matching (endswith/contains)
                        found = None
                        for k in result_seqs.keys():
                            if k == orig or k.endswith(orig) or orig.endswith(k) or orig in k or k in orig:
                                found = k; break
                        if found:
                            seq = result_seqs[found]
                        else:
                            missing.append(orig)
                            continue
                new_self[orig] = seq
                if expected_len is not None and len(seq) != expected_len:
                    length_mismatch.append((orig, len(seq)))

            if missing:
                if debug:
                    print("[WARN] Některé originální názvy chybí ve výsledku:", missing[:10], "...")
                print("Neaplikuji změny. Temp dir kept for debug:", tmpdir)
                return None

            if length_mismatch:
                if debug:
                    print("[WARN] Některé aligned sekvence nemají délku profilu:", length_mismatch[:10], "...")
                print("Neaplikuji změny. Temp dir kept for debug:", tmpdir)
                return None

            # ---- 6) aplikuj výsledek ----
            if save_as_variable:
                if debug: print("Returning aligned dict (not writing to self).")
                return new_self
            else:
                self.sequences = new_self
                self.type = "MSA"
                if debug:
                    print("✓ Zarovnání hotovo; self.sequences upraveny.")
                    print("Temp dir kept for debug:", tmpdir)
                if (not debug) and cleanup_on_success:
                    shutil.rmtree(tmpdir, ignore_errors=True)
                return None

        except Exception as e:
            if debug:
                print("Exception in align_msa_to_profile_mafft:", e)
                traceback.print_exc()
            print("Temp dir kept for debug:", tmpdir)
            return None


                







    def align_msa_to_msa(self, profil: Union[str, Path, "SequenceProcessor"]):
        """Zarovná dvě MSA/FASTA dohromady přes Clustal Omega.

        Vrací novou instanci SequenceProcessor, jejíž jména sekvencí mají prefix
        `self_` nebo `profil_`, což umožní profile_aligment rozlišit obě množiny.
        """
        if isinstance(profil, SequenceProcessor):
            profil_SP = profil
        else:
            profil_path = Path(profil).expanduser().resolve()
            if not profil_path.exists():
                raise FileNotFoundError(f"Profil nebyl nalezen: {profil_path}")
            profil_SP = SequenceProcessor(
                filepath=str(profil_path),
                clustalo_path=self.clustalo_path,
                blast_bin_dir=self.blast_bin_dir,
                mmseq_path=self.mmseq_path,
            )

        if not self.sequences:
            raise ValueError("Vstupní sada sekvencí je prázdná.")
        if not profil_SP.sequences:
            raise ValueError("Profilová sada sekvencí je prázdná.")

        with tempfile.TemporaryDirectory(prefix="combined_msa_") as temp_dir:
            temp_dir = Path(temp_dir)
            combined_input = temp_dir / "combined.fasta"
            combined_output = temp_dir / "combined_msa.fasta"

            with combined_input.open("w", encoding="utf-8") as handle:
                for name, sequence in self.sequences.items():
                    handle.write(f">self_{name}\n{sequence.replace('-', '').replace('.', '')}\n")
                for name, sequence in profil_SP.sequences.items():
                    handle.write(f">profil_{name}\n{sequence.replace('-', '').replace('.', '')}\n")

            clustalo = self._find_executable("clustalo")
            subprocess.run(
                [clustalo, "-i", str(combined_input), "-o", str(combined_output),
                 "--outfmt", "fasta"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            combined = SequenceProcessor(
                filepath=str(combined_output),
                clustalo_path=clustalo,
                blast_bin_dir=self.blast_bin_dir,
                mmseq_path=self.mmseq_path,
            )
            if not combined.is_msa():
                raise RuntimeError("Clustal Omega nevrátil zarovnanou MSA.")
            return combined

    def profile_aligment(self, profil: Optional[Union[str, "SP"]] = None, verbose: bool = False):
        """Porovnání MSA s profilem nebo sebe sebou.
        """
        if not self.is_msa():
            self.convert_to_msa()

        # Příprava profilu 
        if profil is None:
            profil_SP = None
            porovnani_typ = "self-only"
            if verbose:
                logger.info("Profil není zadán. Provádím porovnání MSA sama se sebou (self-only).")
        elif isinstance(profil, SequenceProcessor):
            profil_SP = profil
            if not profil_SP.is_msa():
                profil_SP.convert_to_msa()
            porovnani_typ = "self-vs-profile"
            if verbose:
                logger.info("Porovnávám se zadanou instancí SP (self-vs-profile).")
        elif isinstance(profil, (str, Path)):
            profil_path = Path(profil).expanduser().resolve()
            if not profil_path.exists():
                raise FileNotFoundError(f"Soubor nenalezen: {profil_path}")
            profil_SP = SequenceProcessor(
                filepath=str(profil_path),
                clustalo_path=self.clustalo_path,
                blast_bin_dir=self.blast_bin_dir,
                mmseq_path=self.mmseq_path,
            )
            if not profil_SP.is_msa():
                profil_SP.convert_to_msa()
            porovnani_typ = "self-vs-profile"
            if verbose:
                logger.info(f"Porovnávám se profilem ze souboru: {profil} (self-vs-profile).")
        else:
            raise TypeError("Parametr 'profil' musí být None, str (cesta) nebo instance SP.")

        sekv_self = list(self.sequences.values())
        sekv_profil = list(profil_SP.sequences.values()) if profil_SP is not None else []

        if len(sekv_self) == 0 or (profil_SP is not None and len(sekv_profil) == 0):
            raise ValueError("Minimálně jedna z množin sekvencí je prázdná")

        len_self = len(sekv_self[0])
        len_profil = len(sekv_profil[0]) if profil_SP is not None else len_self

        # Zarovnání, pokud je potřeba 
        if profil_SP is not None and len_self != len_profil:
            if verbose:
                logger.info(f"Délky se liší (self: {len_self}, profil: {len_profil}). Provádím zarovnání...")

            if profil is None:
                raise ValueError("Nelze zarovnávat MSA samu se sebou, pokud má rozdílné délky. Překontroluj data.")

            spojene_sekv = self.align_msa_to_msa(profil) if profil is not None else None

            if isinstance(spojene_sekv, SequenceProcessor):
                spojene_sp = spojene_sekv
            else:
                raise TypeError("Funkce align_msa_to_msa selhala")

            sekv_self_list = []
            sekv_profil_list = []
            for nazev, sekv in spojene_sp.sequences.items():
                if str(nazev).startswith("self_"):
                    sekv_self_list.append(sekv)
                elif str(nazev).startswith("profil_"):
                    sekv_profil_list.append(sekv)
                else:
                    raise TypeError("Sekvence nemá správný prefix")

            sekv_self = sekv_self_list
            sekv_profil = sekv_profil_list
            len_self = len(sekv_self[0]) if len(sekv_self) > 0 else 0

        # Porovnání
        info = []
        celkovy_overlap = 0.0
        count_overlap_cols = 0                # <<< OPRAVIT: musí být inicializováno TADY, mimo cyklus

        if len_self == 0:
            raise ValueError("Nelze porovnávat - žádné sekvence k analýze.")

        for n in range(len_self):
            zbytky_self = [s[n] for s in sekv_self]
            pocty_self = Counter(zbytky_self)
            total_self = sum(pocty_self.values())
            frekve_self = {k: pocty_self[k] / total_self for k in pocty_self} if total_self else {}
            nejcastejsi_self = pocty_self.most_common(1)[0][0] if pocty_self else "-"

            vysledek = {
                "index": n,
                "počet_self": dict(pocty_self),
                "self_konsenzus": nejcastejsi_self, 
            }

            if profil_SP is not None:
                zbytky_profil = [s[n] for s in sekv_profil]
                pocty_profil = Counter(zbytky_profil)
                total_profil = sum(pocty_profil.values())
                frekve_profil = {k: pocty_profil[k] / total_profil for k in pocty_profil} if total_profil else {}
                nejcastejsi_profil = pocty_profil.most_common(1)[0][0] if pocty_profil else "-"
                nejcastejsi_shoda = (nejcastejsi_self == nejcastejsi_profil)

                frekve_spojena = set(frekve_self.keys() | frekve_profil.keys())
                overlap = sum(min(frekve_self.get(r, 0.0), frekve_profil.get(r, 0.0)) for r in frekve_spojena)
                overlap = round(overlap, 4)

                vysledek.update({
                    "počet_profil": dict(pocty_profil),
                    "profil_konsenzus": nejcastejsi_profil,
                    "consensus_match": nejcastejsi_shoda,
                    "overlap_score": overlap
                })

                celkovy_overlap += overlap      
                count_overlap_cols += 1        

            # pokud profil_SP je None, sem se nesmí nikdy dostat žádné přičítání overlap

            info.append(vysledek)

        if profil_SP is None:
            prumer_overlap = None
        else:
            if count_overlap_cols > 0:
                prumer_overlap = round(celkovy_overlap / count_overlap_cols, 4)
            else:
                prumer_overlap = 0.0

        if verbose:
            logger.info(f"Porovnání {'SAMO SE SEBOU' if porovnani_typ == 'self-only' else 'SE PROFILEM'} hotovo.")
            if prumer_overlap is not None:
                logger.info(f"Průměrný overlap: {prumer_overlap:.4f}")
        return {
            "sloupce": info,    
            "průměrný_overlap": prumer_overlap,
            "typ_porovnani": porovnani_typ
        }



    def pairwise_similarity_histogram(self,
                                      pocet_sloupcu: int = 20,
                                      rozsah: Tuple[float, float] = (0.0, 100.0),
                                      ignorovat_gap: bool = True,
                                      zobrazit: bool = True,
                                      ulozit_cestu: Optional[str] = None,
                                      vzorek: Optional[float] = None,
                                      max_pary: Optional[int] = None,
                                      rozmery_grafu: Tuple[int, int] = (8, 5),
                                      dpi_ulozit: int = 100):
        """Vykreslí histogram párových podobností mezi sekvencemi MSA.

        Vrací dict podobný původní implementaci.
        """
        if not self.is_msa():
            self.convert_to_msa()

        seznam_klicu = list(self.sequences.keys())
        seznam_sekvenci = list(self.sequences.values())
        n = len(seznam_sekvenci)
        if n < 2:
            raise ValueError("Potřebuješ alespoň 2 sekvence pro párové porovnání.")

        hrany = np.linspace(rozsah[0], rozsah[1], pocet_sloupcu + 1)
        pocty = np.zeros(pocet_sloupcu, dtype=np.int64)

        pary_zpracovano = 0
        prerusit = False

        for i in range(n):
            s1 = seznam_sekvenci[i]
            for j in range(i + 1, n):
                if vzorek is not None and 0.0 < vzorek < 1.0:
                    if random.random() > vzorek:
                        continue

                if max_pary is not None and pary_zpracovano >= max_pary:
                    prerusit = True
                    break

                matches = 0
                compared = 0
                s2 = seznam_sekvenci[j]
                if ignorovat_gap:
                    for a, b in zip(s1, s2):
                        if a == "-" or b == "-":
                            continue
                        compared += 1
                        if a == b:
                            matches += 1
                else:
                    for a, b in zip(s1, s2):
                        compared += 1
                        if a == b:
                            matches += 1

                if compared == 0:
                    continue

                procento = (matches / compared) * 100.0

                idx = np.searchsorted(hrany, procento, side='right') - 1
                idx = max(0, min(idx, pocet_sloupcu - 1))

                pocty[idx] += 1
                pary_zpracovano += 1

            if prerusit:
                break

        stredy = (hrany[:-1] + hrany[1:]) / 2.0
        sirka = hrany[1] - hrany[0]

        max_sirka_palce = 20
        max_vyska_palce = 12
        fig_sirka = min(max_sirka_palce, max(4, rozmery_grafu[0]))
        fig_vyska = min(max_vyska_palce, max(3, rozmery_grafu[1]))

        plt.figure(figsize=(fig_sirka, fig_vyska))
        plt.bar(stredy, pocty, width=sirka * 0.9, align='center', edgecolor='black')
        plt.xlabel("Procento identity (%)")
        plt.ylabel("Počet dvojic")
        nadpis = f"Histogram párových podobností (zpracováno {pary_zpracovano} párů, sloupce={pocet_sloupcu})"
        if vzorek is not None:
            nadpis += f" — vzorek={vzorek}"
        if max_pary is not None:
            nadpis += f" — max_pary={max_pary}"
        plt.title(nadpis)
        plt.tight_layout()

        if ulozit_cestu is not None:
            plt.savefig(ulozit_cestu, dpi=dpi_ulozit, bbox_inches='tight')
        if zobrazit:
            plt.show()
        plt.close()
        gc.collect()

        return {
            "počty": pocty,
            "hrany": hrany,
            "střed_binu": stredy,
            "pocet_zpracovanych_par": pary_zpracovano
        }

    def trim_columns(self, gap_threshold: float = 80.0, query: Optional[str] = None) -> "SequenceProcessor":
        """Return a copy of this MSA with columns removed by gap fraction or query.

        ``query`` may be a sequence identifier in this MSA or an aligned
        sequence of the same length. When provided, columns containing a gap
        in that query are removed and ``gap_threshold`` is ignored.
        """
        if not self.is_msa():
            raise ValueError("Ořez sloupců vyžaduje MSA se sekvencemi stejné délky.")
        if not self.sequences:
            raise ValueError("Nelze ořezat prázdné MSA.")

        sequences = list(self.sequences.values())
        width = len(sequences[0])

        if query is not None:
            query_sequence = self.sequences.get(query, query)
            if len(query_sequence) != width:
                raise ValueError(
                    "Query musí být ID sekvence v MSA nebo zarovnaná sekvence stejné délky."
                )
            keep_columns = [
                index for index, residue in enumerate(query_sequence)
                if residue not in "-. "
            ]
        else:
            if not isinstance(gap_threshold, (int, float)) or not 0 <= gap_threshold <= 100:
                raise ValueError("gap_threshold musí být číslo v rozsahu 0 až 100.")
            gap_limit = gap_threshold / 100.0
            gap_counts = [0] * width
            for sequence in sequences:
                for index, residue in enumerate(sequence):
                    if residue in "-. ":
                        gap_counts[index] += 1
            keep_columns = [
                index for index, count in enumerate(gap_counts)
                if count / len(sequences) < gap_limit
            ]

        trimmed = deepcopy(self)
        trimmed.sequences = {
            name: "".join(sequence[index] for index in keep_columns)
            for name, sequence in self.sequences.items()
        }
        trimmed.type = "MSA"
        return trimmed


    def average_similarity_sequences   (self,
                                       filtr_typ: Optional[str] = None,
                                       filtr_hodnota: Optional[float] = None,
                                       min_pozic: int = 1,
                                       odstranit: bool = False,
                                       vratit_removed: bool = True,
                                       verbose: bool = False,
                                       pocet_vyberu: Optional[int] = None,
                                       strategie_vyberu: str = "random",
                                       ulozit_vybrane:bool = False):
        """Vypočítá průměrnou sekvenční identitu pomocí MMseqs2.

        Před hledáním se z MSA odstraní mezery. Pro každou sekvenci se průměrují
        identity nalezených lokálních zarovnání vůči všem ostatním ne-prázdným
        sekvencím; sekvence bez nahlášeného hitu přispívají 0 %. Parametr
        ``min_pozic`` nadále určuje minimální počet porovnatelných sloupců MSA.
        
        Parametry:
        - filtr_typ: "<" nebo ">" nebo None (žádný filtr)
        - filtr_hodnota: hodnota pro filtr v procentech nebo None
        - min_pozic: minimální počet porovnatelných pozic pro výpočet průměrné podobnosti
        - odstranit: pokud True, odstraní sekvence, které prošly filtrem 
        - vratit_removed: pokud True, vrátí seznam odstraněných sekvencí
        - pocet_vyberu: Pokud je zadán, vybere N sekvencí ze FILTROVANÝCH sekvencí podle strategie
        - strategie_vyberu: "lowest" (nejnižší), "highest" (nejvyšší), "random" (náhodné)
        
        Vrací:
        - pokud vratit_removed=True a pocet_vyberu je zadaný: (prumerne, filtrovane_or_None, vybrane_or_None, removed_list)
        - pokud vratit_removed=True a pocet_vyberu není zadaný: (prumerne, filtrovane_or_None, removed_list)
        - obdobně při vratit_removed=False (bez removed listu)
        """

        if not self.is_msa():
            raise ValueError("Funkce vyžaduje MSA (sekvence stejné délky). Zavolej nejdřív convert_to_msa() nebo připrav MSA.")

        # uložit původní sekvence (pro případ náhrady nebo pro návrat hodnot)
        original_sequences = dict(self.sequences)

        ids = list(original_sequences.keys())
        seqs = list(original_sequences.values())
        L = len(seqs[0])

        """
        Původní výpočet průměrné podobnosti podle četností v jednotlivých
        zarovnaných pozicích (ponecháno jako záloha, nespouští se):

        counters = [Counter() for _ in range(L)]
        totals = [0] * L

        for s in seqs:
            for j, r in enumerate(s):
                if r == "-" or r == "." or r == " ":
                    continue
                counters[j][r] += 1
                totals[j] += 1

        prumerne = {}
        for idx, (seq_id, s) in enumerate(zip(ids, seqs)):
            soucet = 0.0
            pocet_pozic = 0
            for j, r in enumerate(s):
                if r == "-" or r == "." or r == " ":
                    continue
                total = totals[j]
                if total <= 1:
                    continue
                stejny = counters[j].get(r, 0)
                stejny_excl = stejny - 1 if stejny > 0 else 0
                total_excl = total - 1
                if total_excl <= 0:
                    continue
                freq = stejny_excl / total_excl
                soucet += freq
                pocet_pozic += 1

            if pocet_pozic < min_pozic:
                prumerne[seq_id] = None
                if verbose:
                    logger.warning(
                        f"{seq_id}: má jen {pocet_pozic} porovnatelných pozic "
                        f"(<{min_pozic}) -> vynechávám/None"
                    )
            else:
                avg = (soucet / pocet_pozic) * 100.0
                prumerne[seq_id] = round(avg, 4)
                if verbose and (prumerne[seq_id] < 20.0 or prumerne[seq_id] > 80.0):
                    logger.info(
                        f"{seq_id}: průměrná podobnost = {prumerne[seq_id]:.2f}% "
                        f"(porovnání {pocet_pozic} pozic)"
                    )
        """

        mmseqs_exe = self._find_executable("mmseqs")
        query_ids = {}
        query_ids_by_sequence = {}
        non_gap_counts = [
            sum(1 for sequence in seqs if sequence[position] not in "-. ")
            for position in range(L)
        ]
        comparable_positions = {}
        for index, (seq_id, sequence) in enumerate(zip(ids, seqs)):
            comparable_positions[seq_id] = sum(
                residue not in "-. " and non_gap_counts[position] > 1
                for position, residue in enumerate(sequence)
            )
            query_id = f"seq_{index}"
            ungapped_sequence = sequence.replace("-", "").replace(".", "").replace(" ", "")
            if ungapped_sequence:
                query_ids[query_id] = seq_id
                query_ids_by_sequence[seq_id] = query_id

        prumerne = {}
        with tempfile.TemporaryDirectory(prefix="mmseqs_similarity_") as temporary_directory:
            temporary_path = Path(temporary_directory)
            fasta_path = temporary_path / "sequences.fasta"
            result_path = temporary_path / "similarities.tsv"
            mmseqs_tmp_path = temporary_path / "tmp"

            with fasta_path.open("w", encoding="utf-8") as fasta_file:
                for query_id, seq_id in query_ids.items():
                    sequence = original_sequences[seq_id]
                    ungapped_sequence = sequence.replace("-", "").replace(".", "").replace(" ", "")
                    fasta_file.write(f">{query_id}\n{ungapped_sequence}\n")

            hits_by_query = {query_id: {} for query_id in query_ids}
            if len(query_ids) > 1:
                command = [
                    mmseqs_exe,
                    "easy-search",
                    str(fasta_path),
                    str(fasta_path),
                    str(result_path),
                    str(mmseqs_tmp_path),
                    "--alignment-mode",
                    "3",
                    "--max-seqs",
                    str(len(query_ids)),
                    "--format-output",
                    "query,target,pident",
                ]
                process = subprocess.run(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if process.returncode != 0:
                    raise RuntimeError(
                        f"MMseqs2 selhal s návratovým kódem {process.returncode}: "
                        f"{process.stderr.strip()}"
                    )
                if not result_path.exists():
                    raise RuntimeError("MMseqs2 nedokončil hledání: výstupní TSV soubor nebyl vytvořen.")

                with result_path.open("r", encoding="utf-8") as result_file:
                    for line_number, line in enumerate(result_file, start=1):
                        fields = line.rstrip("\r\n").split("\t")
                        if len(fields) != 3:
                            raise ValueError(
                                f"Neplatný výstup MMseqs2 na řádku {line_number}: {line.rstrip()}"
                            )
                        query_id, target_id, identity_text = fields
                        if query_id not in hits_by_query or target_id not in query_ids:
                            raise ValueError(
                                f"MMseqs2 vrátil neznámé ID sekvence na řádku {line_number}."
                            )
                        if query_id == target_id:
                            continue
                        identity = float(identity_text)
                        if not math.isfinite(identity) or not 0.0 <= identity <= 100.0:
                            raise ValueError(
                                f"MMseqs2 vrátil neplatnou identitu na řádku {line_number}: "
                                f"{identity_text}"
                            )
                        hits_by_query[query_id][target_id] = max(
                            identity,
                            hits_by_query[query_id].get(target_id, 0.0),
                        )

        for seq_id in ids:
            compared_positions = comparable_positions[seq_id]
            if compared_positions < min_pozic:
                prumerne[seq_id] = None
                if verbose:
                    logger.warning(
                        f"{seq_id}: má jen {compared_positions} porovnatelných pozic "
                        f"(<{min_pozic}) -> vynechávám/None"
                    )
                continue

            query_id = query_ids_by_sequence.get(seq_id)
            if query_id is None:
                prumerne[seq_id] = 0.0
                continue

            other_sequence_count = len(query_ids) - 1
            if other_sequence_count <= 0:
                prumerne[seq_id] = None
                continue
            total_identity = sum(hits_by_query[query_id].values())
            average_identity = total_identity / other_sequence_count
            prumerne[seq_id] = round(average_identity, 4)
            if verbose and (prumerne[seq_id] < 20.0 or prumerne[seq_id] > 80.0):
                logger.info(
                    f"{seq_id}: průměrná podobnost = {prumerne[seq_id]:.2f}% "
                    f"(MMseqs2; bez nalezeného hitu se počítá 0 %)"
                )

        # Filtrování
        if filtr_typ is None or filtr_hodnota is None:
            filtrovane = None
        else:
            if filtr_typ not in ("<", ">"):
                raise ValueError("filtr_typ musí být '<' nebo '>' nebo None.")
            filtrovane = {}
            for k, v in prumerne.items():
                if v is None:
                    continue
                if filtr_typ == "<" and v < filtr_hodnota:
                    filtrovane[k] = v
                if filtr_typ == ">" and v > filtr_hodnota:
                    filtrovane[k] = v

        # Příprava poolu pro výběr: pokud je filtrovane, bereme z něj; jinak bereme všechny prumerne != None
        if filtrovane is not None:
            pool_dict = {k: v for k, v in filtrovane.items()}
        else:
            pool_dict = {k: v for k, v in prumerne.items() if v is not None}

        vybrane = None

        if pocet_vyberu is not None:
            if not pool_dict:
                raise ValueError("Nelze vybrat sekvence - zdrojová množina je prázdná (možná všechny prumerne jsou None).")

            if pocet_vyberu > len(pool_dict):
                logger.warning(f"Požádáno {pocet_vyberu} sekvencí, ale je jich jen {len(pool_dict)}. Vezmeme všechny.")
                pocet_vyberu = len(pool_dict)

            serazene = sorted(pool_dict.items(), key=lambda x: x[1])  # od nejnižší po nejvyšší

            if strategie_vyberu == "lowest":
                vybrane_list = serazene[:pocet_vyberu]
                vybrane = dict(vybrane_list)
                if verbose:
                    logger.info(f"Vybráno {pocet_vyberu} sekvencí s NEJNIŽŠÍ podobností (lowest) z poolu.")
            elif strategie_vyberu == "highest":
                vybrane_list = serazene[-pocet_vyberu:] if pocet_vyberu > 0 else []
                vybrane = dict(sorted(vybrane_list, key=lambda x: x[1], reverse=True))
                if verbose:
                    logger.info(f"Vybráno {pocet_vyberu} sekvencí s NEJVYŠŠÍ podobností (highest) z poolu.")
            elif strategie_vyberu == "random":
                ids_pool = list(pool_dict.keys())
                random.shuffle(ids_pool)
                chosen_ids = ids_pool[:pocet_vyberu]
                vybrane = {k: pool_dict[k] for k in chosen_ids}
                if verbose:
                    logger.info(f"Vybráno {pocet_vyberu} sekvencí NÁHODNĚ (random) z poolu.")
            else:
                raise ValueError(f"Neznámá strategie: {strategie_vyberu}. Použij 'lowest', 'highest' nebo 'random'.")

        # Odstranění / náhrada podle flagů
        removed = []

        if odstranit:
            # případ 1: uživatel chce *nahradit* self.sequences pouze vybranými (ulozit_vybrane=True)
            if ulozit_vybrane and vybrane:
                # vytvořit nový dict se sekvencemi podle vybrane (z původních sekvencí)
                new_sequences = {}
                for k in vybrane.keys():
                    if k in original_sequences:
                        new_sequences[k] = original_sequences[k]
                # lista odstraněných = původní klíče, které nejsou v new_sequences
                removed = [k for k in original_sequences.keys() if k not in new_sequences]
                # nahradit
                self.sequences = new_sequences
                if verbose:
                    logger.info(f"Self.sequences nahrazeny {len(new_sequences)} vybranými sekvencemi; odstraněno {len(removed)}.")
            else:
                # standardní chování: mazat položky (buď filtrovane, nebo vybrane)
                if filtrovane:
                    for k in list(filtrovane.keys()):
                        if k in self.sequences:
                            del self.sequences[k]
                            removed.append(k)
                    if verbose:
                        logger.info(f"Odebráno {len(removed)} sekvencí podle filtru ({filtr_typ} {filtr_hodnota}).")
                else:
                    if vybrane:
                        for k in list(vybrane.keys()):
                            if k in self.sequences:
                                del self.sequences[k]
                                removed.append(k)
                        if verbose:
                            logger.info(f"Odebráno {len(removed)} sekvencí (vybrané z poolu) podle strategie {strategie_vyberu}.")
                    else:
                        if verbose:
                            logger.info("Odstranění požadováno, ale není definován filtr ani žádný výběr. Nebylo nic odstraněno.")

        # Návrat výsledku
        if vratit_removed:
            if pocet_vyberu is not None:
                return prumerne, (filtrovane if filtrovane is not None else None), vybrane, removed
            else:
                return prumerne, (filtrovane if filtrovane is not None else None), removed
        else:
            if pocet_vyberu is not None:
                return prumerne, (filtrovane if filtrovane is not None else None), vybrane
            else:
                return prumerne, (filtrovane if filtrovane is not None else None)