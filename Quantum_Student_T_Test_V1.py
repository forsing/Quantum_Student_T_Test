# Quantum_Student_T_Test 



# ======================================================================
# Quantum_Student_T_Test_V1.py
# ======================================================================
#
# Quantum Student T-Test V1
#
# Paired Student Statistic
# Dual Predictive Quantum Memory
# Adaptive Qiskit Rotation
# Coherent Predictive Interference
# Exact Complex Polynomial Normalization
# Exact Global MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# Lokalna kvantna simulacija.
# Bez klasicnog ML regresora.
# Bez klasifikatora.
# Bez slucajnog generisanja kombinacija.
# Bez Statevector -> 7 x 39 projekcije.
#
# ======================================================================


import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import math
import random
import re

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

TOTAL = math.comb(N, K)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

MAX_RUN = 4

BLOCK_WIDTH = 4

MAP_BLOCK = 128

MEMORY_SHRINKAGE = 18.0

INTERFERENCE_VISIBILITY = 0.75

MIN_PAIRED_SAMPLES = 12

DETAILS = False

TOL = 1.0e-9

LINE = "=" * 66


# ======================================================================
# STUDENT PARAMETRI
# ======================================================================

@dataclass(frozen=True)
class Parameters:

    window: int

    sensitivity: float


PARAMETERS = (

    Parameters(24, 0.50),
    Parameters(24, 1.00),

    Parameters(64, 0.50),
    Parameters(64, 1.00),

    Parameters(128, 0.50),
    Parameters(128, 1.00),

    Parameters(256, 0.50),
    Parameters(256, 1.00),

    # window = 0 koristi sve prethodne greske.

    Parameters(0, 0.50),
    Parameters(0, 1.00),

)


# ======================================================================
# POMOCNE FUNKCIJE
# ======================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def format_numbers(numbers):

    return " ".join(
        f"{int(x):02d}"
        for x in numbers
    )


def longest_run(numbers):

    numbers = tuple(
        sorted(int(x) for x in numbers)
    )

    if not numbers:
        return 0

    result = 1
    current = 1

    for a, b in zip(
        numbers,
        numbers[1:]
    ):

        if b == a + 1:
            current += 1
        else:
            current = 1

        result = max(
            result,
            current
        )

    return result


def check_probability(value):

    value = float(value)

    require(
        math.isfinite(value),
        "Verovatnoca nije konacna."
    )

    require(
        0.0 < value <= 1.0 + TOL,
        "Verovatnoca je van dozvoljenih granica."
    )

    return value


# ======================================================================
# CSV BEZ HEDERA
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            tokens = [
                token
                for token in re.split(
                    r"[,;\s]+",
                    line
                )
                if token
            ]

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem tacno {K} brojeva."
                )

            try:

                numbers = [
                    int(token)
                    for token in tokens
                ]

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan intervala 1-39."
                )

            rows.append(
                sorted(x - 1 for x in numbers)
            )

    require(
        len(rows) >= 100,
        f"{path.name}: nedovoljno istorijskih kola."
    )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def incidence_matrix(draws, n):

    matrix = np.zeros(
        (len(draws), n),
        dtype=np.int8
    )

    matrix[
        np.arange(len(draws))[:, None],
        draws
    ] = 1

    require(
        np.all(
            matrix.sum(axis=1)
            == draws.shape[1]
        ),
        "Neispravna matrica istorijskih kombinacija."
    )

    return matrix


# ======================================================================
# KVANTNI REGISTRI
# ======================================================================
#
# 39 brojeva rasporedjuje se u:
#
# 9 registara sa po 4 kubita
# 1 registar sa 3 kubita
#
# Lokalna konfiguracija predstavlja podskup
# brojeva unutar odgovarajuceg registra.
#
# Jedna kombinacija od sedam brojeva ima
# jedinstvenu konfiguraciju svih registara.
#
# ======================================================================

@dataclass(frozen=True)
class Register:

    start: int

    width: int

    @property
    def stop(self):

        return self.start + self.width

    @property
    def dimension(self):

        return 1 << self.width


def build_registers(n):

    registers = []

    for start in range(
        0,
        n,
        BLOCK_WIDTH
    ):

        width = min(
            BLOCK_WIDTH,
            n - start
        )

        registers.append(
            Register(
                start=start,
                width=width
            )
        )

    require(
        sum(
            register.width
            for register in registers
        ) == n,
        "Registri ne obuhvataju sve brojeve."
    )

    return tuple(registers)


@lru_cache(maxsize=None)
def population_counts(width):

    result = np.asarray(
        [
            int(value).bit_count()
            for value in range(1 << width)
        ],
        dtype=np.int16
    )

    result.setflags(
        write=False
    )

    return result


def register_codes(
    incidence,
    register
):

    selected = incidence[
        :,
        register.start:register.stop
    ].astype(
        np.int64
    )

    powers = (
        1 << np.arange(
            register.width,
            dtype=np.int64
        )
    )

    codes = (
        selected @ powers
    )

    require(
        np.all(codes >= 0)
        and np.all(
            codes < register.dimension
        ),
        "Neispravan kod kvantnog registra."
    )

    return codes.astype(
        np.int16
    )


# ======================================================================
# QISKIT MEMORIJSKO KODIRANJE
# ======================================================================
#
# Svaki stvarni lokalni ishod pretvara se u
# kompleksno kvantno stanje.
#
# RY kodira prisustvo ili odsustvo broja.
# RZ kodira faznu informaciju.
# CP povezuje lokalne kubite.
#
# Dve putanje koriste razlicite kvantne faze.
#
# Putanja A:
#     prethodno stanje registra
#
# Putanja B:
#     promena izmedju dva prethodna stanja
#
# ======================================================================

@lru_cache(maxsize=None)
def quantum_encoding_table(
    width,
    branch
):

    width = int(width)

    require(
        branch in ("A", "B"),
        "Nepoznata kvantna putanja."
    )

    dimension = 1 << width

    table = np.empty(
        (dimension, dimension),
        dtype=np.complex128
    )

    for event in range(dimension):

        circuit = QuantumCircuit(
            width
        )

        if branch == "A":

            contrast = 0.22
            phase = 0.085
            coupling = 0.070

        else:

            contrast = 0.28
            phase = -0.110
            coupling = -0.090

        for qubit in range(width):

            present = (
                event >> qubit
            ) & 1

            direction = (
                1.0 if present else -1.0
            )

            circuit.ry(
                math.pi / 2.0
                + contrast * direction,
                qubit
            )

            circuit.rz(
                phase * direction,
                qubit
            )

        for qubit in range(
            width - 1
        ):

            left = (
                event >> qubit
            ) & 1

            right = (
                event >> (qubit + 1)
            ) & 1

            relation = (
                1.0
                if left == right
                else -1.0
            )

            circuit.cp(
                coupling * relation,
                qubit,
                qubit + 1
            )

        if width >= 3:

            circuit.cp(
                coupling / 2.0,
                0,
                width - 1
            )

        state = Statevector.from_instruction(
            circuit
        )

        amplitude = np.asarray(
            state.data,
            dtype=np.complex128
        )

        norm = float(
            np.vdot(
                amplitude,
                amplitude
            ).real
        )

        require(
            abs(norm - 1.0) < TOL,
            "Qiskit memorijsko stanje nije normalizovano."
        )

        # Fiksiranje globalne faze omogucava
        # dosledno koherentno sabiranje istorije.

        reference_phase = np.angle(
            amplitude[0]
        )

        amplitude = (
            amplitude
            * np.exp(
                -1j * reference_phase
            )
        )

        table[event] = amplitude

    require(
        np.all(np.isfinite(table)),
        "Qiskit tabela sadrzi NaN ili Inf."
    )

    table.setflags(
        write=False
    )

    return table


# ======================================================================
# HRONOLOSKI KONTEKST
# ======================================================================
#
# Za predikciju kola t:
#
# A(t) = X(t-1)
#
# B(t) = X(t-1) XOR X(t-2)
#
# Tek posle stvarnog ishoda X(t) sme se
# azurirati odgovarajuca kvantna memorija.
#
# ======================================================================

def build_contexts(
    codes,
    branch
):

    count = len(codes)

    contexts = np.zeros(
        count + 1,
        dtype=np.int16
    )

    if branch == "A":

        contexts[1:] = codes

    elif branch == "B":

        contexts[1] = codes[0]

        if count >= 2:

            contexts[2:] = (
                codes[1:]
                ^ codes[:-1]
            )

    else:

        raise ValueError(
            "Nepoznata putanja."
        )

    return contexts


# ======================================================================
# ADAPTIVNA KVANTNA MEMORIJA
# ======================================================================
#
# Za svaki kontekst zadrzava se koherentni
# zbir amplituda poznatih narednih ishoda.
#
# Lokalna memorija:
#
# L_c(t) = sum_{j<t, context_j=c} |psi_j>
#
# Globalna memorija:
#
# G(t) = sum_{j<t} |psi_j>
#
# Prediktivno stanje:
#
# |phi_c> = normalize(
#     L_c(t) + lambda * G(t) / t
# )
#
# Sve prethodne tranzicije ostaju ukljucene.
#
# ======================================================================

def quantum_register_history(
    codes,
    width,
    branch
):

    count = len(codes)

    dimension = 1 << width

    table = quantum_encoding_table(
        width,
        branch
    )

    contexts = build_contexts(
        codes,
        branch
    )

    encoded = table[
        codes
    ]

    global_memory = np.zeros(
        (count + 1, dimension),
        dtype=np.complex128
    )

    global_memory[1:] = np.cumsum(
        encoded,
        axis=0
    )

    local_memory = np.zeros_like(
        global_memory
    )

    # Za svaki kontekst ekskluzivni kumulativni zbir.
    #
    # Tekuci ishod nije ukljucen u sopstvenu
    # predikciju.

    for context in range(dimension):

        positions = np.flatnonzero(
            contexts == context
        )

        if len(positions) == 0:
            continue

        known = positions[
            positions < count
        ]

        if len(known) == 0:
            continue

        cumulative = np.cumsum(
            encoded[known],
            axis=0
        )

        # Svako naredno pojavljivanje konteksta
        # dobija samo ranije poznate amplitude.

        if len(positions) > 1:

            local_memory[
                positions[1:]
            ] = cumulative[
                :len(positions) - 1
            ]

    times = np.arange(
        count + 1,
        dtype=np.float64
    )

    denominators = np.maximum(
        times,
        1.0
    )

    global_average = (
        global_memory
        / denominators[:, None]
    )

    combined = (
        local_memory
        +
        MEMORY_SHRINKAGE
        * global_average
    )

    # Prvi red predstavlja stanje pre prvog
    # poznatog kola i ne koristi se u evaluaciji.

    combined[0] = table[0]

    norms = np.linalg.norm(
        combined,
        axis=1
    )

    require(
        np.all(norms > 1.0e-14),
        "Kvantna memorija ima nultu normu."
    )

    combined /= norms[:, None]

    require(
        np.allclose(
            np.sum(
                np.abs(combined) ** 2,
                axis=1
            ),
            1.0,
            atol=TOL,
            rtol=0.0
        ),
        "Kvantna memorija nije normalizovana."
    )

    require(
        np.all(
            np.abs(combined) > 1.0e-14
        ),
        "Degenerisana lokalna amplituda."
    )

    return combined


# ======================================================================
# DVE PREDIKTIVNE PUTANJE
# ======================================================================

@dataclass
class RegisterHistory:

    register: Register

    codes: np.ndarray

    amplitude_a: np.ndarray

    amplitude_b: np.ndarray


@dataclass
class DualHistory:

    registers: tuple

    n: int

    k: int

    count: int


def build_dual_history(
    draws,
    n,
    k
):

    incidence = incidence_matrix(
        draws,
        n
    )

    geometry = build_registers(
        n
    )

    histories = []

    for register in geometry:

        codes = register_codes(
            incidence,
            register
        )

        amplitude_a = quantum_register_history(
            codes,
            register.width,
            "A"
        )

        amplitude_b = quantum_register_history(
            codes,
            register.width,
            "B"
        )

        histories.append(
            RegisterHistory(
                register=register,
                codes=codes,
                amplitude_a=amplitude_a,
                amplitude_b=amplitude_b
            )
        )

    return DualHistory(
        registers=tuple(histories),
        n=n,
        k=k,
        count=len(draws)
    )


# ======================================================================
# EXACT COMPLEX POLYNOMIAL NORMALIZATION
# ======================================================================
#
# Za svaku sedmorku S:
#
# A(S) = product_r A_r(mask_r(S))
# B(S) = product_r B_r(mask_r(S))
#
# Potrebne tri tacne velicine:
#
# ZA  = sum_S |A(S)|^2
# ZB  = sum_S |B(S)|^2
# ZAB = sum_S A(S) conjugate(B(S))
#
# Racunaju se kao koeficijent z^7 proizvoda
# lokalnih generisucih polinoma.
#
# ZAB cuva relativne kompleksne faze.
#
# ======================================================================

@dataclass
class QuantumPartitions:

    za: np.ndarray

    zb: np.ndarray

    zab: np.ndarray


def polynomial_convolution(
    current,
    local,
    k
):

    rows = current.shape[0]

    result = np.zeros(
        (rows, k + 1),
        dtype=np.complex128
    )

    maximum = min(
        local.shape[1] - 1,
        k
    )

    for degree in range(
        maximum + 1
    ):

        result[:, degree:] += (
            current[:, :k + 1 - degree]
            * local[:, degree, None]
        )

    return result


def exact_quantum_partitions(
    history
):

    rows = history.count + 1

    k = history.k

    pa = np.zeros(
        (rows, k + 1),
        dtype=np.complex128
    )

    pb = np.zeros_like(
        pa
    )

    pab = np.zeros_like(
        pa
    )

    pa[:, 0] = 1.0
    pb[:, 0] = 1.0
    pab[:, 0] = 1.0

    for item in history.registers:

        width = item.register.width

        degree = population_counts(
            width
        )

        local_a = np.zeros(
            (rows, width + 1),
            dtype=np.complex128
        )

        local_b = np.zeros_like(
            local_a
        )

        local_ab = np.zeros_like(
            local_a
        )

        aa = (
            np.abs(item.amplitude_a) ** 2
        )

        bb = (
            np.abs(item.amplitude_b) ** 2
        )

        ab = (
            item.amplitude_a
            * item.amplitude_b.conj()
        )

        for j in range(
            width + 1
        ):

            selected = (
                degree == j
            )

            local_a[:, j] = (
                aa[:, selected].sum(axis=1)
            )

            local_b[:, j] = (
                bb[:, selected].sum(axis=1)
            )

            local_ab[:, j] = (
                ab[:, selected].sum(axis=1)
            )

        pa = polynomial_convolution(
            pa,
            local_a,
            k
        )

        pb = polynomial_convolution(
            pb,
            local_b,
            k
        )

        pab = polynomial_convolution(
            pab,
            local_ab,
            k
        )

    require(
        np.max(np.abs(pa[:, k].imag)) < TOL,
        "ZA ima nedozvoljen imaginarni deo."
    )

    require(
        np.max(np.abs(pb[:, k].imag)) < TOL,
        "ZB ima nedozvoljen imaginarni deo."
    )

    za = pa[:, k].real.copy()

    zb = pb[:, k].real.copy()

    zab = pab[:, k].copy()

    require(
        np.all(np.isfinite(za))
        and np.all(np.isfinite(zb))
        and np.all(np.isfinite(zab)),
        "Neispravna kvantna normalizacija."
    )

    require(
        np.all(za > 0.0)
        and np.all(zb > 0.0),
        "Nepozitivna normalizacija putanje."
    )

    normalized_overlap = (
        zab
        / np.sqrt(za * zb)
    )

    require(
        np.all(
            np.abs(normalized_overlap)
            <= 1.0 + 1.0e-8
        ),
        "Narusen Cauchy-Schwarz uslov."
    )

    return QuantumPartitions(
        za=za,
        zb=zb,
        zab=zab
    )


# ======================================================================
# ISTORIJSKE AMPLITUDE STVARNIH ISHODA
# ======================================================================

def observed_amplitudes(
    history,
    partitions
):

    count = history.count

    rows = np.arange(
        count
    )

    amplitude_a = np.ones(
        count,
        dtype=np.complex128
    )

    amplitude_b = np.ones(
        count,
        dtype=np.complex128
    )

    for item in history.registers:

        amplitude_a *= (
            item.amplitude_a[
                rows,
                item.codes
            ]
        )

        amplitude_b *= (
            item.amplitude_b[
                rows,
                item.codes
            ]
        )

    amplitude_a /= np.sqrt(
        partitions.za[:-1]
    )

    amplitude_b /= np.sqrt(
        partitions.zb[:-1]
    )

    require(
        np.all(np.abs(amplitude_a) > 0.0)
        and np.all(np.abs(amplitude_b) > 0.0),
        "Nulta amplituda istorijskog ishoda."
    )

    return (
        amplitude_a,
        amplitude_b
    )


# ======================================================================
# UPARENE PREDIKTIVNE GRESKE
# ======================================================================
#
# Za isti stvarni ishod S_t:
#
# loss_A(t) = -log P_A(S_t)
# loss_B(t) = -log P_B(S_t)
#
# d(t) = loss_B(t) - loss_A(t)
#
# Pozitivna vrednost favorizuje A.
# Negativna vrednost favorizuje B.
#
# ======================================================================

@dataclass
class PairedEvidence:

    amplitude_a: np.ndarray

    amplitude_b: np.ndarray

    loss_a: np.ndarray

    loss_b: np.ndarray

    difference: np.ndarray

    overlap: np.ndarray


def build_paired_evidence(
    history,
    partitions
):

    amplitude_a, amplitude_b = (
        observed_amplitudes(
            history,
            partitions
        )
    )

    probability_a = (
        np.abs(amplitude_a) ** 2
    )

    probability_b = (
        np.abs(amplitude_b) ** 2
    )

    require(
        np.all(probability_a > 0.0)
        and np.all(probability_a <= 1.0 + TOL),
        "Neispravna raspodela putanje A."
    )

    require(
        np.all(probability_b > 0.0)
        and np.all(probability_b <= 1.0 + TOL),
        "Neispravna raspodela putanje B."
    )

    loss_a = -np.log(
        probability_a
    )

    loss_b = -np.log(
        probability_b
    )

    difference = (
        loss_b - loss_a
    )

    # Prvi red nema prethodnu istoriju.

    difference[0] = 0.0

    overlap = (
        partitions.zab
        / np.sqrt(
            partitions.za
            * partitions.zb
        )
    )

    return PairedEvidence(
        amplitude_a=amplitude_a,
        amplitude_b=amplitude_b,
        loss_a=loss_a,
        loss_b=loss_b,
        difference=difference,
        overlap=overlap
    )


# ======================================================================
# PAIRED STUDENT T-STATISTIC
# ======================================================================
#
# t = mean(d) / (std(d) / sqrt(n))
#
# Koriste se iskljucivo prethodne razlike
# prediktivnih gresaka.
#
# Studentova statistika upravlja kvantnim
# uglom. Ne koristi se kao formalni dokaz
# statisticke znacajnosti.
#
# ======================================================================

def paired_student_series(
    differences,
    window
):

    differences = np.asarray(
        differences,
        dtype=np.float64
    )

    count = len(
        differences
    )

    require(
        np.all(np.isfinite(differences)),
        "Neispravne razlike prediktivnih gresaka."
    )

    prefix = np.zeros(
        count + 1,
        dtype=np.float64
    )

    squares = np.zeros_like(
        prefix
    )

    prefix[1:] = np.cumsum(
        differences
    )

    squares[1:] = np.cumsum(
        differences ** 2
    )

    result = np.zeros(
        count + 1,
        dtype=np.float64
    )

    samples = np.zeros(
        count + 1,
        dtype=np.int32
    )

    for t in range(
        1,
        count + 1
    ):

        if window == 0:

            start = 1

        else:

            start = max(
                1,
                t - window
            )

        n = t - start

        samples[t] = n

        if n < MIN_PAIRED_SAMPLES:
            continue

        total = float(
            prefix[t] - prefix[start]
        )

        total_square = float(
            squares[t] - squares[start]
        )

        mean = total / n

        centered = (
            total_square
            - total * total / n
        )

        if centered < 0.0:

            require(
                centered > -1.0e-8
                * max(1.0, total_square),
                "Negativna varijansa Studentovih razlika."
            )

            centered = 0.0

        variance = (
            centered / (n - 1)
        )

        if variance <= 1.0e-20:

            if abs(mean) <= 1.0e-12:

                result[t] = 0.0

            else:

                # Granicni slucaj konstantne
                # nenulte razlike gresaka.

                result[t] = math.copysign(
                    1.0e8,
                    mean
                )

        else:

            result[t] = (
                mean
                * math.sqrt(n)
                / math.sqrt(variance)
            )

    require(
        np.all(np.isfinite(result)),
        "Studentova statistika nije konacna."
    )

    return (
        result,
        samples
    )


# ======================================================================
# QISKIT STUDENT CONTROL
# ======================================================================
#
# t > 0 daje vecu amplitudu putanji A.
# t < 0 daje vecu amplitudu putanji B.
#
# theta = pi/2 - arctan(sensitivity * t)
#
# RY(theta)|0> =
#
# cos(theta/2)|0> + sin(theta/2)|1>
#
# Kubit odredjuje koherentno ucesce
# dve prediktivne putanje.
#
# ======================================================================

def student_rotation_angle(
    statistic,
    sensitivity
):

    statistic = float(statistic)

    angle = (
        math.pi / 2.0
        -
        math.atan(
            sensitivity * statistic
        )
    )

    require(
        0.0 <= angle <= math.pi,
        "Studentov kvantni ugao nije ispravan."
    )

    return angle


def qiskit_student_control(
    statistic,
    sensitivity
):

    angle = student_rotation_angle(
        statistic,
        sensitivity
    )

    circuit = QuantumCircuit(1)

    circuit.ry(
        angle,
        0
    )

    state = Statevector.from_instruction(
        circuit
    )

    amplitudes = np.asarray(
        state.data,
        dtype=np.complex128
    )

    require(
        abs(
            float(
                np.vdot(
                    amplitudes,
                    amplitudes
                ).real
            )
            - 1.0
        ) < TOL,
        "Studentov kontrolni kubit nije normalizovan."
    )

    return amplitudes


@lru_cache(maxsize=1)
def qiskit_recombination():

    circuit = QuantumCircuit(1)

    circuit.h(0)

    matrix = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128
    )

    require(
        np.allclose(
            matrix.conj().T @ matrix,
            np.eye(2),
            atol=TOL,
            rtol=0.0
        ),
        "Interferometrijski operator nije unitaran."
    )

    matrix.setflags(
        write=False
    )

    return matrix


# ======================================================================
# VEKTORIZOVANO IZVRSAVANJE STUDENTOVOG KUBITA
# ======================================================================
#
# RY(theta) = cos(theta/2) I - i sin(theta/2) Y
#
# Qiskit daje bazne amplitude za uglove 0 i pi.
#
# Linearna kombinacija reprodukuje istu
# familiju Qiskit RY operatora za sve uglove.
#
# ======================================================================

@lru_cache(maxsize=1)
def qiskit_rotation_basis():

    first = QuantumCircuit(1)
    second = QuantumCircuit(1)

    first.ry(
        0.0,
        0
    )

    second.ry(
        math.pi,
        0
    )

    zero = np.asarray(
        Statevector.from_instruction(
            first
        ).data,
        dtype=np.complex128
    )

    one = np.asarray(
        Statevector.from_instruction(
            second
        ).data,
        dtype=np.complex128
    )

    zero.setflags(write=False)
    one.setflags(write=False)

    return (
        zero,
        one
    )


def student_control_history(
    statistics,
    sensitivity
):

    statistics = np.asarray(
        statistics,
        dtype=np.float64
    )

    angles = (
        math.pi / 2.0
        -
        np.arctan(
            sensitivity * statistics
        )
    )

    zero, one = qiskit_rotation_basis()

    controls = (
        np.cos(
            angles[:, None] / 2.0
        )
        * zero[None, :]
        +
        np.sin(
            angles[:, None] / 2.0
        )
        * one[None, :]
    )

    require(
        np.allclose(
            np.sum(
                np.abs(controls) ** 2,
                axis=1
            ),
            1.0,
            atol=TOL,
            rtol=0.0
        ),
        "Istorijski kontrolni kubiti nisu normalizovani."
    )

    return controls


# ======================================================================
# KOherentNA INTERFERENCIJA PREDIKCIJA
# ======================================================================
#
# A(S) i B(S) su normalizovane amplitude
# kompletne sedmorke.
#
# c0, c1 su amplitude Studentovog kubita.
#
# Posle Hadamardovog kola:
#
# plus  = (c0*A + c1*B) / sqrt(2)
# minus = (c0*A - c1*B) / sqrt(2)
#
# Konacna masa:
#
# M(S) =
#     (1+v)|plus|^2
#     + (1-v)|minus|^2
#
# v je vidljivost interferencije.
#
# ======================================================================

def interference_mass(
    amplitude_a,
    amplitude_b,
    control_a,
    control_b
):

    matrix = qiskit_recombination()

    first = (
        control_a * amplitude_a
    )

    second = (
        control_b * amplitude_b
    )

    plus = (
        matrix[0, 0] * first
        + matrix[0, 1] * second
    )

    minus = (
        matrix[1, 0] * first
        + matrix[1, 1] * second
    )

    mass = (
        (1.0 + INTERFERENCE_VISIBILITY)
        * np.abs(plus) ** 2
        +
        (1.0 - INTERFERENCE_VISIBILITY)
        * np.abs(minus) ** 2
    )

    return mass


def combined_partition(
    overlap,
    control_a,
    control_b
):

    result = (
        np.abs(control_a) ** 2
        + np.abs(control_b) ** 2
        +
        2.0
        * INTERFERENCE_VISIBILITY
        * np.real(
            control_a
            * np.conjugate(control_b)
            * overlap
        )
    )

    require(
        np.all(np.isfinite(result)),
        "Normalizacija interferencije nije konacna."
    )

    require(
        np.all(result > 0.0),
        "Normalizacija interferencije nije pozitivna."
    )

    return result


# ======================================================================
# HRONOLOSKA EVALUACIJA
# ======================================================================

@dataclass
class StudentEvaluation:

    parameters: Parameters

    statistics: np.ndarray

    samples: np.ndarray

    controls: np.ndarray

    partition: np.ndarray

    losses: np.ndarray


def evaluate_student(
    evidence,
    parameters
):

    statistics, samples = paired_student_series(
        evidence.difference,
        parameters.window
    )

    controls = student_control_history(
        statistics,
        parameters.sensitivity
    )

    partition = combined_partition(
        evidence.overlap,
        controls[:, 0],
        controls[:, 1]
    )

    observed = interference_mass(
        evidence.amplitude_a,
        evidence.amplitude_b,
        controls[:-1, 0],
        controls[:-1, 1]
    )

    require(
        np.all(np.isfinite(observed)),
        "Neispravne istorijske mase interferencije."
    )

    require(
        np.all(observed > 0.0),
        "Nepozitivna masa istorijskog ishoda."
    )

    probabilities = (
        observed / partition[:-1]
    )

    require(
        np.all(probabilities > 0.0)
        and np.all(probabilities <= 1.0 + TOL),
        "Neispravna istorijska verovatnoca."
    )

    losses = -np.log(
        probabilities
    )

    require(
        np.all(np.isfinite(losses)),
        "Studentov NLL nije konacan."
    )

    return StudentEvaluation(
        parameters=parameters,
        statistics=statistics,
        samples=samples,
        controls=controls,
        partition=partition,
        losses=losses
    )


# ======================================================================
# PRIPREMA MODELA
# ======================================================================

@dataclass
class PreparedModel:

    history: DualHistory

    partitions: QuantumPartitions

    evidence: PairedEvidence


def prepare_model(
    draws,
    n,
    k
):

    history = build_dual_history(
        draws,
        n,
        k
    )

    partitions = exact_quantum_partitions(
        history
    )

    evidence = build_paired_evidence(
        history,
        partitions
    )

    return PreparedModel(
        history=history,
        partitions=partitions,
        evidence=evidence
    )


# ======================================================================
# IZBOR PARAMETARA
# ======================================================================

@dataclass
class ValidationResult:

    parameters: Parameters

    validation_nll: float


def choose_parameters(
    draws,
    train_end,
    valid_end
):

    # Test podaci nisu dostupni pri izboru.

    prepared = prepare_model(
        draws[:valid_end],
        N,
        K
    )

    best_parameters = None

    best_loss = math.inf

    for parameters in PARAMETERS:

        evaluation = evaluate_student(
            prepared.evidence,
            parameters
        )

        loss = float(
            evaluation.losses[
                train_end:valid_end
            ].mean()
        )

        require(
            math.isfinite(loss),
            "Validacioni NLL nije konacan."
        )

        if DETAILS:

            print(
                "PARAM",
                parameters,
                f"NLL {loss:.8f}"
            )

        if loss < best_loss:

            best_loss = loss

            best_parameters = parameters

    require(
        best_parameters is not None,
        "Izbor Studentovog modela nije uspeo."
    )

    return ValidationResult(
        parameters=best_parameters,
        validation_nll=best_loss
    )


# ======================================================================
# NEXT KVANTNA RASPODELA
# ======================================================================

@dataclass
class NextRegister:

    register: Register

    amplitude_a: np.ndarray

    amplitude_b: np.ndarray


@dataclass
class NextDistribution:

    registers: tuple

    n: int

    k: int

    za: float

    zb: float

    overlap: complex

    control: np.ndarray

    partition: float

    statistic: float

    samples: int


def build_next_distribution(
    prepared,
    evaluation
):

    history = prepared.history

    partitions = prepared.partitions

    evidence = prepared.evidence

    registers = tuple(
        NextRegister(
            register=item.register,
            amplitude_a=item.amplitude_a[-1].copy(),
            amplitude_b=item.amplitude_b[-1].copy()
        )
        for item in history.registers
    )

    statistic = float(
        evaluation.statistics[-1]
    )

    samples = int(
        evaluation.samples[-1]
    )

    # Direktno Qiskit izvrsavanje za NEXT.

    control = qiskit_student_control(
        statistic,
        evaluation.parameters.sensitivity
    )

    require(
        np.allclose(
            control,
            evaluation.controls[-1],
            atol=TOL,
            rtol=0.0
        ),
        "NEXT kontrolni kubit nije dosledan."
    )

    overlap = complex(
        evidence.overlap[-1]
    )

    partition = float(
        combined_partition(
            overlap,
            control[0],
            control[1]
        )
    )

    require(
        abs(
            partition
            - evaluation.partition[-1]
        ) < TOL,
        "NEXT interferencija nije dosledna."
    )

    return NextDistribution(
        registers=registers,
        n=history.n,
        k=history.k,
        za=float(partitions.za[-1]),
        zb=float(partitions.zb[-1]),
        overlap=overlap,
        control=control,
        partition=partition,
        statistic=statistic,
        samples=samples
    )


# ======================================================================
# VEROVATNOCA KONKRETNE KOMBINACIJE
# ======================================================================

def indices_to_mask(indices):

    mask = 0

    for index in indices:

        mask |= (
            1 << int(index)
        )

    return mask


def mask_to_indices(mask, n):

    mask = int(mask)

    return tuple(
        index
        for index in range(n)
        if (mask >> index) & 1
    )


def combination_amplitudes(
    distribution,
    indices
):

    indices = tuple(
        int(x)
        for x in indices
    )

    require(
        len(indices) == distribution.k,
        "Pogresna kardinalnost kombinacije."
    )

    require(
        len(set(indices)) == distribution.k,
        "Duplikati u kombinaciji."
    )

    require(
        all(
            0 <= x < distribution.n
            for x in indices
        ),
        "Broj izvan opsega."
    )

    mask = indices_to_mask(
        indices
    )

    a = 1.0 + 0.0j
    b = 1.0 + 0.0j

    for item in distribution.registers:

        register = item.register

        local_mask = (
            mask >> register.start
        ) & (
            register.dimension - 1
        )

        a *= item.amplitude_a[
            local_mask
        ]

        b *= item.amplitude_b[
            local_mask
        ]

    a /= math.sqrt(
        distribution.za
    )

    b /= math.sqrt(
        distribution.zb
    )

    return (
        a,
        b
    )


def combination_probability(
    distribution,
    indices
):

    a, b = combination_amplitudes(
        distribution,
        indices
    )

    mass = float(
        interference_mass(
            a,
            b,
            distribution.control[0],
            distribution.control[1]
        )
    )

    return check_probability(
        mass / distribution.partition
    )


# ======================================================================
# EXACT GLOBAL MAP
# ======================================================================
#
# Meet-in-the-middle po granici registara.
#
# Leva i desna polovina zasebno cuvaju
# kompleksne amplitude obe putanje.
#
# Za svaku podelu kardinalnosti:
#
# k_left + k_right = 7
#
# Svaka sedmorka se obradjuje tacno jednom.
#
# Kombinovanje amplituda prethodi racunanju
# verovatnoce cele sedmorke.
#
# ======================================================================

@dataclass
class HalfSpace:

    masks: np.ndarray

    amplitude_a: np.ndarray

    amplitude_b: np.ndarray


def build_half_space(
    registers,
    start,
    stop,
    selected
):

    width = stop - start

    if (
        selected < 0
        or selected > width
    ):

        return HalfSpace(
            masks=np.empty(
                0,
                dtype=np.int64
            ),
            amplitude_a=np.empty(
                0,
                dtype=np.complex128
            ),
            amplitude_b=np.empty(
                0,
                dtype=np.complex128
            )
        )

    count = math.comb(
        width,
        selected
    )

    masks = np.fromiter(
        (
            indices_to_mask(values)
            for values in combinations(
                range(start, stop),
                selected
            )
        ),
        dtype=np.int64,
        count=count
    )

    require(
        len(masks) == count,
        "Nepotpuna polovina prostora kombinacija."
    )

    a = np.ones(
        count,
        dtype=np.complex128
    )

    b = np.ones(
        count,
        dtype=np.complex128
    )

    for item in registers:

        register = item.register

        require(
            start <= register.start
            and register.stop <= stop,
            "Registar prelazi granicu polovine."
        )

        local = (
            masks >> register.start
        ) & (
            register.dimension - 1
        )

        a *= item.amplitude_a[
            local
        ]

        b *= item.amplitude_b[
            local
        ]

    return HalfSpace(
        masks=masks,
        amplitude_a=a,
        amplitude_b=b
    )


def forbidden_masks(
    masks,
    max_run
):

    # Uzastopni niz duzine max_run+1 postoji
    # ako se u svim pomerenim maskama poklapa
    # najmanje jedan bit.

    common = masks.copy()

    for shift in range(
        1,
        max_run + 1
    ):

        common &= (
            masks >> shift
        )

    return common != 0


@dataclass
class MAPResult:

    indices: tuple

    probability: float

    mass: float

    visited: int

    allowed: int

    direct_partition: float


def exact_global_map(
    distribution,
    max_run=MAX_RUN,
    block_size=MAP_BLOCK
):

    n = distribution.n
    k = distribution.k

    registers = distribution.registers

    require(
        len(registers) >= 2,
        "Nedovoljno registara za globalnu pretragu."
    )

    require(
        n < 63,
        "Bitmaske zahtevaju manje od 63 broja."
    )

    require(
        block_size >= 1,
        "Neispravna velicina MAP bloka."
    )

    split_register = (
        len(registers) // 2
    )

    left_registers = registers[
        :split_register
    ]

    right_registers = registers[
        split_register:
    ]

    split = (
        right_registers[0].register.start
    )

    root_a = math.sqrt(
        distribution.za
    )

    root_b = math.sqrt(
        distribution.zb
    )

    control_a = distribution.control[0]
    control_b = distribution.control[1]

    best_mass = -math.inf
    best_indices = None

    visited = 0
    allowed = 0

    partition_parts = []

    for left_count in range(k + 1):

        right_count = (
            k - left_count
        )

        if left_count > split:
            continue

        if right_count > n - split:
            continue

        left = build_half_space(
            registers=left_registers,
            start=0,
            stop=split,
            selected=left_count
        )

        right = build_half_space(
            registers=right_registers,
            start=split,
            stop=n,
            selected=right_count
        )

        if (
            len(left.masks) == 0
            or len(right.masks) == 0
        ):
            continue

        visited += (
            len(left.masks)
            * len(right.masks)
        )

        # Ogranicenje privremene memorije
        # za velike desne polovine.

        actual_block = min(
            block_size,
            max(
                1,
                250000 // len(right.masks)
            )
        )

        for start in range(
            0,
            len(left.masks),
            actual_block
        ):

            stop = min(
                start + actual_block,
                len(left.masks)
            )

            a = (
                left.amplitude_a[
                    start:stop,
                    None
                ]
                *
                right.amplitude_a[
                    None,
                    :
                ]
            ) / root_a

            b = (
                left.amplitude_b[
                    start:stop,
                    None
                ]
                *
                right.amplitude_b[
                    None,
                    :
                ]
            ) / root_b

            masses = interference_mass(
                a,
                b,
                control_a,
                control_b
            )

            require(
                np.all(np.isfinite(masses)),
                "MAP sadrzi NaN ili Inf."
            )

            require(
                np.all(masses > 0.0),
                "MAP sadrzi nepozitivne mase."
            )

            # Nezavisna direktna normalizacija
            # svih sedmorki pre NEXT ogranicenja.

            partition_parts.append(
                float(
                    masses.sum(
                        dtype=np.float64
                    )
                )
            )

            masks = (
                left.masks[
                    start:stop,
                    None
                ]
                |
                right.masks[
                    None,
                    :
                ]
            )

            forbidden = forbidden_masks(
                masks,
                max_run
            )

            allowed += (
                masses.size
                - int(
                    np.count_nonzero(
                        forbidden
                    )
                )
            )

            masses[forbidden] = -np.inf

            position = int(
                np.argmax(masses)
            )

            i, j = np.unravel_index(
                position,
                masses.shape
            )

            mass = float(
                masses[i, j]
            )

            if not math.isfinite(mass):
                continue

            selected_mask = int(
                masks[i, j]
            )

            indices = mask_to_indices(
                selected_mask,
                n
            )

            if (
                mass > best_mass
                or
                (
                    mass == best_mass
                    and
                    (
                        best_indices is None
                        or indices < best_indices
                    )
                )
            ):

                best_mass = mass
                best_indices = indices

    require(
        visited == math.comb(n, k),
        "MAP nije pregledao sve kombinacije."
    )

    require(
        best_indices is not None,
        "Globalni maksimum nije pronadjen."
    )

    require(
        len(best_indices) == k,
        "MAP ima neispravnu kardinalnost."
    )

    require(
        longest_run(best_indices) <= max_run,
        "MAP ima nedozvoljen niz."
    )

    direct_partition = math.fsum(
        partition_parts
    )

    require(
        math.isclose(
            direct_partition,
            distribution.partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-10
        ),
        "Direktna i polinomska normalizacija se razlikuju."
    )

    probability = combination_probability(
        distribution,
        best_indices
    )

    require(
        math.isclose(
            probability,
            best_mass / distribution.partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-15
        ),
        "MAP nije dosledan direktnoj Qiskit amplitudi."
    )

    return MAPResult(
        indices=best_indices,
        probability=probability,
        mass=best_mass,
        visited=visited,
        allowed=allowed,
        direct_partition=direct_partition
    )


# ======================================================================
# TACNE MARGINALNE VEROVATNOCE
# ======================================================================
#
# Za odredjeni broj i izbacuju se sve lokalne
# konfiguracije koje ga ne sadrze.
#
# Zatim se ponavlja kompleksna polinomska
# normalizacija sa fiksiranim brojem.
#
# Marginale sluze samo za proveru.
#
# ======================================================================

def restricted_partition(
    distribution,
    required_number
):

    k = distribution.k

    pa = np.zeros(
        k + 1,
        dtype=np.complex128
    )

    pb = np.zeros_like(pa)
    pab = np.zeros_like(pa)

    pa[0] = 1.0
    pb[0] = 1.0
    pab[0] = 1.0

    for item in distribution.registers:

        register = item.register

        dimension = register.dimension

        states = np.arange(
            dimension,
            dtype=np.int64
        )

        degree = population_counts(
            register.width
        )

        valid = np.ones(
            dimension,
            dtype=bool
        )

        if (
            register.start
            <= required_number
            < register.stop
        ):

            bit = (
                required_number
                - register.start
            )

            valid = (
                (states >> bit) & 1
            ).astype(bool)

        local_a = np.zeros(
            register.width + 1,
            dtype=np.complex128
        )

        local_b = np.zeros_like(
            local_a
        )

        local_ab = np.zeros_like(
            local_a
        )

        for j in range(
            register.width + 1
        ):

            selected = (
                valid & (degree == j)
            )

            a = item.amplitude_a[
                selected
            ]

            b = item.amplitude_b[
                selected
            ]

            local_a[j] = np.vdot(
                a,
                a
            )

            local_b[j] = np.vdot(
                b,
                b
            )

            local_ab[j] = np.sum(
                a * b.conj()
            )

        pa = np.convolve(
            pa,
            local_a
        )[:k + 1]

        pb = np.convolve(
            pb,
            local_b
        )[:k + 1]

        pab = np.convolve(
            pab,
            local_ab
        )[:k + 1]

    first = (
        pa[k].real
        / distribution.za
    )

    second = (
        pb[k].real
        / distribution.zb
    )

    overlap = (
        pab[k]
        /
        math.sqrt(
            distribution.za
            * distribution.zb
        )
    )

    a = distribution.control[0]
    b = distribution.control[1]

    result = (
        abs(a) ** 2 * first
        +
        abs(b) ** 2 * second
        +
        2.0
        * INTERFERENCE_VISIBILITY
        * np.real(
            a
            * np.conjugate(b)
            * overlap
        )
    )

    return float(result)


def exact_marginals(
    distribution
):

    marginals = np.asarray(
        [
            restricted_partition(
                distribution,
                number
            )
            / distribution.partition
            for number in range(
                distribution.n
            )
        ],
        dtype=np.float64
    )

    require(
        np.all(np.isfinite(marginals)),
        "Marginalne verovatnoce nisu konacne."
    )

    require(
        np.all(marginals >= -TOL),
        "Negativna marginalna verovatnoca."
    )

    require(
        np.all(marginals <= 1.0 + TOL),
        "Marginalna verovatnoca veca od jedan."
    )

    require(
        abs(
            float(marginals.sum())
            - distribution.k
        ) < 1.0e-8,
        "Zbir marginalnih verovatnoca nije sedam."
    )

    return marginals


# ======================================================================
# INTERNA PROVERA STUDENTOVE STATISTIKE
# ======================================================================

def check_student_statistic():

    differences = np.asarray(
        [
            0.00,
            0.12,
            -0.04,
            0.15,
            0.07,
            0.19,
            -0.08,
            0.11,
            0.02,
            0.13,
            0.18,
            -0.02,
            0.17,
            0.06,
            0.14,
            0.09,
            -0.03,
            0.16,
            0.05,
            0.12,
        ],
        dtype=np.float64
    )

    for window in (
        12,
        16,
        0
    ):

        statistics, samples = paired_student_series(
            differences,
            window
        )

        for t in range(
            1,
            len(differences) + 1
        ):

            start = (
                1
                if window == 0
                else max(1, t - window)
            )

            values = differences[
                start:t
            ]

            require(
                samples[t] == len(values),
                "Pogresan broj uparenih uzoraka."
            )

            if len(values) < MIN_PAIRED_SAMPLES:

                require(
                    statistics[t] == 0.0,
                    "Preuranjena Studentova statistika."
                )

                continue

            expected = (
                values.mean()
                /
                (
                    values.std(ddof=1)
                    / math.sqrt(len(values))
                )
            )

            require(
                abs(
                    statistics[t] - expected
                ) < 1.0e-9,
                "Studentova statistika nije ispravna."
            )


# ======================================================================
# PROVERA KONTROLNOG KUBITA
# ======================================================================

def check_student_control():

    statistics = np.asarray(
        [
            -10.0,
            -3.0,
            -1.0,
            0.0,
            1.0,
            3.0,
            10.0
        ],
        dtype=np.float64
    )

    for sensitivity in (
        0.50,
        1.00
    ):

        vectorized = student_control_history(
            statistics,
            sensitivity
        )

        for index, statistic in enumerate(
            statistics
        ):

            direct = qiskit_student_control(
                statistic,
                sensitivity
            )

            require(
                np.allclose(
                    direct,
                    vectorized[index],
                    atol=1.0e-10,
                    rtol=0.0
                ),
                "Qiskit rotacije nisu dosledne."
            )

        positive = qiskit_student_control(
            3.0,
            sensitivity
        )

        negative = qiskit_student_control(
            -3.0,
            sensitivity
        )

        require(
            abs(positive[0]) ** 2
            > abs(positive[1]) ** 2,
            "Pozitivna statistika ne favorizuje A."
        )

        require(
            abs(negative[1]) ** 2
            > abs(negative[0]) ** 2,
            "Negativna statistika ne favorizuje B."
        )


# ======================================================================
# MALI KONTROLNI PROBLEM
# ======================================================================

def internal_draws():

    return np.asarray(
        [
            [0, 1, 2, 3, 5, 7, 9],
            [1, 2, 3, 4, 6, 8, 10],
            [0, 2, 4, 5, 6, 7, 10],
            [1, 3, 4, 5, 7, 8, 9],
            [0, 1, 2, 6, 7, 9, 10],
            [0, 2, 3, 4, 5, 8, 10],
            [1, 2, 4, 6, 7, 8, 9],
            [0, 1, 3, 5, 6, 9, 10],
            [0, 2, 3, 6, 7, 8, 10],
            [1, 2, 4, 5, 6, 8, 9],
            [0, 1, 3, 4, 7, 9, 10],
            [0, 2, 4, 5, 7, 8, 9],
            [1, 2, 3, 5, 6, 9, 10],
            [0, 1, 4, 6, 7, 8, 10],
            [0, 2, 3, 4, 5, 7, 9],
            [1, 3, 4, 5, 6, 8, 10],
        ],
        dtype=np.int16
    )


def check_small_problem():

    draws = internal_draws()

    n = 11
    k = 7

    prepared = prepare_model(
        draws,
        n,
        k
    )

    evaluation = evaluate_student(
        prepared.evidence,
        PARAMETERS[0]
    )

    distribution = build_next_distribution(
        prepared,
        evaluation
    )

    result = exact_global_map(
        distribution,
        max_run=MAX_RUN,
        block_size=7
    )

    brute_total = 0.0

    brute_best = -math.inf

    brute_allowed = 0

    sum_a = 0.0
    sum_b = 0.0

    direct_overlap = 0.0 + 0.0j

    brute_marginals = np.zeros(
        n,
        dtype=np.float64
    )

    for indices in combinations(
        range(n),
        k
    ):

        a, b = combination_amplitudes(
            distribution,
            indices
        )

        sum_a += abs(a) ** 2
        sum_b += abs(b) ** 2

        direct_overlap += (
            a * np.conjugate(b)
        )

        probability = combination_probability(
            distribution,
            indices
        )

        brute_total += probability

        brute_marginals[
            np.asarray(
                indices,
                dtype=np.int64
            )
        ] += probability

        if longest_run(indices) <= MAX_RUN:

            brute_allowed += 1

            brute_best = max(
                brute_best,
                probability
            )

    require(
        abs(sum_a - 1.0) < 1.0e-9,
        "Putanja A nije normalizovana."
    )

    require(
        abs(sum_b - 1.0) < 1.0e-9,
        "Putanja B nije normalizovana."
    )

    require(
        abs(
            direct_overlap
            - distribution.overlap
        ) < 1.0e-9,
        "Kompleksni preklop nije tacan."
    )

    require(
        abs(
            brute_total - 1.0
        ) < 1.0e-9,
        "Zajednicka raspodela nije normalizovana."
    )

    require(
        math.isclose(
            brute_best,
            result.probability,
            rel_tol=1.0e-9,
            abs_tol=1.0e-12
        ),
        "Globalni maksimum nije tacan."
    )

    require(
        result.allowed == brute_allowed,
        "Neispravan broj dozvoljenih kombinacija."
    )

    marginals = exact_marginals(
        distribution
    )

    require(
        np.allclose(
            marginals,
            brute_marginals,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Marginalne verovatnoce nisu tacne."
    )


# ======================================================================
# PROVERA HRONOLOGIJE
# ======================================================================

def check_chronology():

    draws = internal_draws()

    n = 11
    k = 7

    parameters = PARAMETERS[1]

    complete = prepare_model(
        draws,
        n,
        k
    )

    complete_evaluation = evaluate_student(
        complete.evidence,
        parameters
    )

    for t in (
        4,
        8,
        12,
        14,
        15
    ):

        partial = prepare_model(
            draws[:t],
            n,
            k
        )

        partial_evaluation = evaluate_student(
            partial.evidence,
            parameters
        )

        for full_register, partial_register in zip(
            complete.history.registers,
            partial.history.registers
        ):

            require(
                np.allclose(
                    full_register.amplitude_a[t],
                    partial_register.amplitude_a[-1],
                    atol=TOL,
                    rtol=0.0
                ),
                "Buduci podatak menja putanju A."
            )

            require(
                np.allclose(
                    full_register.amplitude_b[t],
                    partial_register.amplitude_b[-1],
                    atol=TOL,
                    rtol=0.0
                ),
                "Buduci podatak menja putanju B."
            )

        require(
            abs(
                complete_evaluation.statistics[t]
                - partial_evaluation.statistics[-1]
            ) < 1.0e-8,
            "Buduci rezultat menja Studentovu statistiku."
        )

        distribution = build_next_distribution(
            partial,
            partial_evaluation
        )

        probability = combination_probability(
            distribution,
            draws[t]
        )

        require(
            abs(
                -math.log(probability)
                - complete_evaluation.losses[t]
            ) < 1.0e-8,
            "Hronoloski NLL nije dosledan."
        )


# ======================================================================
# GLAVNE INTERNE PROVERE
# ======================================================================

def run_internal_checks():

    require(
        TOTAL == 15380937,
        "Pogresan broj Loto 7/39 kombinacija."
    )

    require(
        len(FILES) == 3,
        "Potrebna su tri CSV fajla."
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje nisu jedinstvene."
    )

    require(
        0.0 < INTERFERENCE_VISIBILITY < 1.0,
        "Neispravna vidljivost interferencije."
    )

    require(
        MEMORY_SHRINKAGE > 0.0,
        "Neispravan parametar memorije."
    )

    require(
        len(PARAMETERS) > 0,
        "Nema parametara za validaciju."
    )

    for parameters in PARAMETERS:

        require(
            parameters.window == 0
            or parameters.window >= MIN_PAIRED_SAMPLES,
            "Nedovoljna Studentova memorija."
        )

        require(
            parameters.sensitivity > 0.0,
            "Neispravna osetljivost kontrolnog kubita."
        )

    for width in (
        3,
        4
    ):

        for branch in (
            "A",
            "B"
        ):

            quantum_encoding_table(
                width,
                branch
            )

    check_student_statistic()

    check_student_control()

    check_small_problem()

    check_chronology()


# ======================================================================
# REZULTAT
# ======================================================================

@dataclass
class PredictionResult:

    path: Path

    validation_nll: float

    test_nll: float

    test_a: float

    test_b: float

    numbers: tuple

    probability: float

    parameters: Parameters

    statistic: float

    samples: int

    control_a: float

    control_b: float

    marginals: np.ndarray

    distribution: NextDistribution

    visited: int

    allowed: int

    history_size: int


# ======================================================================
# OBRADA JEDNOG CSV FAJLA
# ======================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    count = len(draws)

    train_end = int(
        count * TRAIN_RATIO
    )

    valid_end = int(
        count
        * (TRAIN_RATIO + VALID_RATIO)
    )

    require(
        MIN_PAIRED_SAMPLES
        < train_end
        < valid_end
        < count,
        "Neispravne hronoloske granice."
    )

    # --------------------------------------------------------------
    # 1. HRONOLOSKA VALIDACIJA
    # --------------------------------------------------------------

    selection = choose_parameters(
        draws,
        train_end,
        valid_end
    )

    # --------------------------------------------------------------
    # 2. CELOKUPNA HRONOLOSKA KVANTNA MEMORIJA
    # --------------------------------------------------------------

    prepared = prepare_model(
        draws,
        N,
        K
    )

    evaluation = evaluate_student(
        prepared.evidence,
        selection.parameters
    )

    # --------------------------------------------------------------
    # 3. PROVERA VALIDACIJE
    # --------------------------------------------------------------

    repeated_validation = float(
        evaluation.losses[
            train_end:valid_end
        ].mean()
    )

    require(
        abs(
            repeated_validation
            - selection.validation_nll
        ) < 1.0e-8,
        "Ponovljena validacija nije dosledna."
    )

    # --------------------------------------------------------------
    # 4. NEZAVISNI HRONOLOSKI TEST
    # --------------------------------------------------------------

    test_nll = float(
        evaluation.losses[
            valid_end:count
        ].mean()
    )

    test_a = float(
        prepared.evidence.loss_a[
            valid_end:count
        ].mean()
    )

    test_b = float(
        prepared.evidence.loss_b[
            valid_end:count
        ].mean()
    )

    require(
        math.isfinite(test_nll)
        and math.isfinite(test_a)
        and math.isfinite(test_b),
        "Test NLL nije konacan."
    )

    # --------------------------------------------------------------
    # 5. NEXT STUDENTOVA KVANTNA ROTACIJA
    # --------------------------------------------------------------

    distribution = build_next_distribution(
        prepared,
        evaluation
    )

    require(
        prepared.history.count == count,
        "Nepotpuna istorijska memorija."
    )

    # --------------------------------------------------------------
    # 6. TACNE MARGINALNE VEROVATNOCE
    # --------------------------------------------------------------

    marginals = exact_marginals(
        distribution
    )

    # --------------------------------------------------------------
    # 7. EXACT GLOBAL MAP
    # --------------------------------------------------------------

    result = exact_global_map(
        distribution,
        max_run=MAX_RUN,
        block_size=MAP_BLOCK
    )

    require(
        result.visited == TOTAL,
        "Nisu obradjene sve sedmorke."
    )

    require(
        0 < result.allowed <= TOTAL,
        "Neispravan broj dozvoljenih sedmorki."
    )

    numbers = tuple(
        int(x) + 1
        for x in result.indices
    )

    require(
        len(numbers) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(numbers)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N,
        "NEXT je izvan intervala 1-39."
    )

    require(
        longest_run(numbers) <= MAX_RUN,
        "NEXT sadrzi vise od cetiri uzastopna broja."
    )

    control_a = float(
        abs(distribution.control[0]) ** 2
    )

    control_b = float(
        abs(distribution.control[1]) ** 2
    )

    return PredictionResult(
        path=path,
        validation_nll=selection.validation_nll,
        test_nll=test_nll,
        test_a=test_a,
        test_b=test_b,
        numbers=numbers,
        probability=result.probability,
        parameters=selection.parameters,
        statistic=distribution.statistic,
        samples=distribution.samples,
        control_a=control_a,
        control_b=control_b,
        marginals=marginals,
        distribution=distribution,
        visited=result.visited,
        allowed=result.allowed,
        history_size=count
    )


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
# ======================================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.numbers != second.numbers:
            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)
        print(second.path.name)

        marginal_difference = float(
            np.max(
                np.abs(
                    first.marginals
                    - second.marginals
                )
            )
        )

        probability_difference = abs(
            first.probability
            - second.probability
        )

        control_difference = float(
            np.max(
                np.abs(
                    first.distribution.control
                    - second.distribution.control
                )
            )
        )

        amplitude_difference = 0.0

        for item_a, item_b in zip(
            first.distribution.registers,
            second.distribution.registers
        ):

            first_difference = float(
                np.max(
                    np.abs(
                        item_a.amplitude_a
                        - item_b.amplitude_a
                    )
                )
            )

            second_difference = float(
                np.max(
                    np.abs(
                        item_a.amplitude_b
                        - item_b.amplitude_b
                    )
                )
            )

            amplitude_difference = max(
                amplitude_difference,
                first_difference,
                second_difference
            )

        if (
            marginal_difference > 1.0e-10
            or probability_difference > 1.0e-15
        ):

            print(
                "Razlicite kvantne raspodele imaju isti MAP."
            )

        elif (
            amplitude_difference < 1.0e-11
            and control_difference < 1.0e-11
        ):

            print(
                "Kvantne memorije su numericki iste."
            )

            print(
                "Potrebna je provera degeneracije."
            )

        else:

            print(
                "Razlicite kvantne amplitude daju isti NEXT."
            )

            print(
                "Marginalna provera nije utvrdila razliku raspodela."
            )

        if DETAILS:

            print(
                f"Razlika margina   | {marginal_difference:.12e}"
            )

            print(
                f"Razlika amplituda | {amplitude_difference:.12e}"
            )

            print(
                f"Razlika kontrole  | {control_difference:.12e}"
            )

            print(
                f"Razlika MAP P     | {probability_difference:.12e}"
            )


# ======================================================================
# ISPIS
# ======================================================================

def print_header():

    print(LINE)

    print("Quantum Student T-Test V1")

    print("Paired Prediction Errors | Dual Quantum Memory")

    print("Adaptive Qiskit Rotation | Coherent Interference")

    print("Exact Complex Normalization | Exact Global MAP")

    print(LINE)


def print_result(result):

    print()

    print(result.path.name)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"STUDENT    | t = {result.statistic:+.6f}"
    )

    print(
        f"NEXT       | {format_numbers(result.numbers)}"
    )

    if DETAILS:

        print(
            f"PUTANJA A  | NLL {result.test_a:.8f}"
        )

        print(
            f"PUTANJA B  | NLL {result.test_b:.8f}"
        )

        print(
            f"KONTROLA A | {result.control_a:.8f}"
        )

        print(
            f"KONTROLA B | {result.control_b:.8f}"
        )

        print(
            f"UZORCI     | {result.samples}"
        )

        print(
            f"ISTORIJA   | {result.history_size}"
        )

        print(
            f"MAP P      | {result.probability:.12e}"
        )

        print(
            f"PREGLEDANO | {result.visited}"
        )

        print(
            f"DOZVOLJENO | {result.allowed}"
        )

        print(
            f"PARAMETRI  | {result.parameters}"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_header()

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        print_result(
            result
        )

        results.append(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla."
    )

    check_duplicate_predictions(
        results
    )

    print()

    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Student T-Test V1
Paired Prediction Errors | Dual Quantum Memory
Adaptive Qiskit Rotation | Coherent Interference
Exact Complex Normalization | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54712070
TEST       | NLL 16.55010105
STUDENT    | t = +0.488748
NEXT       | 01 05 08 23 24 33 34

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54856633
TEST       | NLL 16.54929298
STUDENT    | t = +0.273973
NEXT       | 03 13 16 21 22 23 24

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.55065137
TEST       | NLL 16.55190668
STUDENT    | t = +1.529781
NEXT       | 04 08 23 26 29 32 34

==================================================================
"""



"""
Upareni Studentov t-test za adaptivno upravljanje kvantnom predikcijom.
\[
t=\frac{\bar d}{s_d/\sqrt n}
\]

Za NEXT:
- Dve konkurentske kvantne prediktivne putanje.
- Hronološko praćenje razlika njihovih prediktivnih grešaka.
- Studentovu statistiku za procenu stabilnosti prednosti jedne putanje.
- Adaptivne Qiskit rotacije prema toj statistici.
- Koherentno objedinjavanje amplituda.
- Zajedničku raspodelu sedmorki i Exact Global MAP.
Studentova statistika neposredno upravlja učenjem kvantnog modela.

Način da t-statistika podešava Qiskit rotaciju samo na osnovu grešaka iz već završenih kola.


- Uparena Studentova t-statistika.
- Dve konkurentske kvantne prediktivne putanje.
- Adaptivna Qiskit rotacija prema prethodnim prediktivnim greškama.
- Koherentna interferencija amplituda kompletnih sedmorki.
- Hronološki izbor dužine memorije Studentove statistike.
- Exact Global MAP svih 15.380.937 kombinacija.

Bez klasičnog ML regresora.


Značenje STUDENT rezultata
- t > 0 — veća amplituda putanje A.
- t < 0 — veća amplituda putanje B.
- t = 0 — jednako učešće obe putanje.

Studentova statistika računa se klasično i neposredno upravlja kvantnom rotacijom. 
Qiskit amplitude obe putanje učestvuju u konačnoj predikciji.

Ugrađene su provere statistike, hronologije, kvantnih rotacija, kompleksne normalizacije i globalnog maksimuma.
"""
