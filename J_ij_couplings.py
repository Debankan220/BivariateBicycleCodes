"""Log-odds-ratio couplings J_ij for every edge (i,j) of the clique.

For a pair of data qubits (i, j) let P11 = P(both fail), P10 = P(only i fails),
P01 = P(only j fails), P00 = P(neither fails). Then

    J_ij = log( (P11 * P00) / (P10 * P01) )

Two ways of getting the marginals that feed this formula:

    J_ij_sampling  marginals estimated by Monte Carlo (cer_tools.py already wrote
                   them as "correlated_weights_*.txt"); we only convert them to J_ij.
    J_ij_exact     marginals computed exactly by propagating every single fault
                   through the circuit (no sampling noise).

Plus J_ij_old, the earlier definition log(P_ij / (P_i P_j)), kept for comparison.

File format (one qubit or pair per line):

    1:0.0123            single-qubit marginal  P_i   (qubits numbered from 1)
    (1,5):0.0004        pair line: P_ij  in the input, J_ij in the J_ij output

Command line:

    python J_ij_couplings.py sampling --base <folder> [--shots 1000000]
    python J_ij_couplings.py exact    --base <folder> [--tmp-dir TMP]
    python J_ij_couplings.py old      --base <folder> [--smoothing 1.0]

Or from Python:

    from J_ij_couplings import J_ij_sampling, J_ij_exact
    J_ij_sampling("my_data_folder")
    J_ij_exact("my_data_folder")

Folder layout under <base>:

    correlated_weights_sampling/           input, written by cer_tools.py: sampled
                                           marginals (J_ij_sampling, J_ij_old) and the
                                           pair list (J_ij_exact)
    correlated_weights(couplings)_sampling/ output of J_ij_sampling
    two_qubit_marginals/                   output of J_ij_sampling (P00 P01 P10 P11)
    correlated_weights(couplings)_old/     output of J_ij_old
    correlated_weights_exact/              output of J_ij_exact (exact marginals)
    correlated_weights(couplings)_exact/   output of J_ij_exact (exact J_ij)
"""
import argparse
import glob
import math
import os
import pickle

import numpy as np


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------

def coupling(p11, p10, p01, p00, eps):
    """J_ij from the four joint probabilities.

    eps is added to every probability so that an exact zero (e.g. an event never
    seen in the samples) does not give log(0) or a division by zero. Use
    eps = 1/shots: about one count's worth of smoothing."""
    return math.log(((p11 + eps) * (p00 + eps)) / ((p10 + eps) * (p01 + eps)))


def joint_probs(p_i, p_j, p11):
    """(P10, P01, P00) from the two single-qubit marginals and P11."""
    p10 = p_i - p11                    # i fails, j does not
    p01 = p_j - p11                    # j fails, i does not
    p00 = 1.0 - p10 - p01 - p11        # all four probabilities sum to 1
    return p10, p01, p00


def parse_pair(line):
    """'(i,j):value' -> (i, j, value)."""
    key, val = line.rsplit(":", 1)
    i, j = (int(x) for x in key.strip("()").split(","))
    return i, j, float(val)


def write_lines(path, lines):
    """Write a list of strings to a file, one per line."""
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# Method 1: couplings from Monte Carlo (sampled) marginals
# --------------------------------------------------------------------------

def J_ij_sampling(base, shots=1_000_000, paths=None):
    """Convert sampled marginals into couplings J_ij.

    base   folder holding correlated_weights_sampling/correlated_weights_*.txt
    shots  number of Monte Carlo shots used to make those files (sets eps)
    paths  optional explicit list of input files (default: every file in
           {base}/correlated_weights_sampling/)

    Writes the J_ij files and, for inspection, the raw four-outcome
    probabilities of every pair."""
    eps = 1 / shots

    if paths is None:
        paths = sorted(glob.glob(f"{base}/correlated_weights_sampling/correlated_weights_*.txt"))

    out_dir = f"{base}/correlated_weights(couplings)_sampling"
    marg_dir = f"{base}/two_qubit_marginals"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(marg_dir, exist_ok=True)

    for path in paths:
        lines = [l.strip() for l in open(path) if l.strip()]

        # Single-qubit marginals P_i, keyed by qubit number.
        single = {int(l.split(":")[0]): float(l.split(":")[1])
                  for l in lines if not l.startswith("(")}

        out = []                                    # lines of the J_ij file
        marg = ["# (i,j):P00 P01 P10 P11   (raw, unsmoothed)"]

        for line in lines:
            if not line.startswith("("):
                out.append(line)                    # single-qubit line: unchanged
                continue

            i, j, p11 = parse_pair(line)
            p10, p01, p00 = joint_probs(single[i], single[j], p11)

            out.append(f"({i},{j}):{coupling(p11, p10, p01, p00, eps)}")
            marg.append(f"({i},{j}):{p00:.10e} {p01:.10e} {p10:.10e} {p11:.10e}")

        name = os.path.basename(path)
        write_lines(os.path.join(out_dir, name), out)
        write_lines(os.path.join(marg_dir, name), marg)
        print(f"{len(marg) - 1} edges -> {os.path.join(out_dir, name)}")




# --------------------------------------------------------------------------
# Method 2: exact couplings from fault propagation (no sampling)
# --------------------------------------------------------------------------
#
# Idea: put ONE fault at a time into the circuit, propagate it, and record
# which data qubits end up with an X error. Different fault locations are
# independent and the outcomes of one location are mutually exclusive, so the
# marginals follow in closed form. With a_g(i) = P(location g flips qubit i):
#
#     P_i        = (1 - prod_g (1 - 2 a_g(i))) / 2
#     P(i xor j) = (1 - prod_g (1 - 2 b_g(ij))) / 2,   b_g = P(g flips exactly one of i, j)
#     P11        = (P_i + P_j - P(i xor j)) / 2
#
# Fault locations (only the X part of a Pauli matters for X errors on data):
#
#     MeasZ  X before the measurement          p_meas
#     PrepZ  X after the preparation           p_init
#     IDLE   X or Y (2 of 3 Paulis)            2/3 p_idle
#     CNOT   15 Paulis, grouped by X action:   4/15 p_cnot each group
#              control only, target only, both

def fault_patterns(cycle, lin_order, data_qubits, simulate_circuitX):
    """List every single-fault outcome of the circuit.

    Returns one entry per outcome: (position, cnot key, kind, x_pattern)
      position   gate index in the circuit (each gate use is its own location)
      cnot key   (control, target) for CNOTs, else None (to look up its own rate)
      kind       'meas', 'init', 'idle' or 'cnot'
      x_pattern  boolean array over data qubits: which ones end with an X error
    """
    data_pos = [lin_order[q] for q in data_qubits]
    out = []
    for t, gate in enumerate(cycle):
        before, after = cycle[:t], cycle[t + 1:]
        name = gate[0]

        # Build the list of circuits, each with one fault inserted at gate t.
        if name == "MeasZ":
            faults = [(None, "meas", before + [("X", gate[1]), gate] + after)]
        elif name == "PrepZ":
            faults = [(None, "init", before + [gate, ("X", gate[1])] + after)]
        elif name == "IDLE":
            faults = [(None, "idle", before + [("X", gate[1])] + after)]
        elif name == "CNOT":
            key = (gate[1], gate[2])
            faults = [(key, "cnot", before + [gate, e] + after)
                      for e in (("X", gate[1]),            # control only
                                ("X", gate[2]),            # target only
                                ("XX", gate[1], gate[2]))]  # both
        else:
            continue

        # Propagate each faulty circuit and keep the resulting data-qubit X errors.
        for key, kind, circuit in faults:
            state = simulate_circuitX(circuit, lin_order)
            out.append((t, key, kind, state[data_pos].astype(bool)))
    return out


def outcome_prob(key, kind, rates, cnot_rates):
    """Probability of one fault outcome at a location."""
    if kind == "meas":
        return rates["meas"]
    if kind == "init":
        return rates["init"]
    if kind == "idle":
        return rates["idle"] * 2 / 3
    # CNOT: use this gate's own rate if it has one, else the global rate.
    return cnot_rates.get(key, rates["cnot"]) * 4 / 15


def J_ij_exact(base, shots=1_000_000, tmp_dir="TMP"):
    """Exact marginals and couplings J_ij, no Monte Carlo sampling noise.

    base      folder holding correlated_weights_sampling/correlated_weights_*.txt
              (used only for the list of pairs and the file names)
    shots     only sets eps = 1/shots so J_ij matches J_ij_sampling
    tmp_dir   folder with the pickled circuit/error-rate data
              (mydata_*_p_{p}_sig_{sig}_cycles_*_s_{s})

    Writes exact marginals to correlated_weights_exact/ and exact J_ij to
    correlated_weights(couplings)_exact/."""
    eps = 1 / shots

    from cer_tools import simulate_circuitX

    w_dir = f"{base}/correlated_weights_exact"
    j_dir = f"{base}/correlated_weights(couplings)_exact"
    os.makedirs(w_dir, exist_ok=True)
    os.makedirs(j_dir, exist_ok=True)

    patterns_cache = {}      # fault patterns depend only on the circuit: reuse them

    for wpath in sorted(glob.glob(f"{base}/correlated_weights_sampling/correlated_weights_*.txt")):
        name = os.path.basename(wpath)

        # File name -> matching pickle, e.g. correlated_weights_p_0.001_sig_10_s_3.txt
        tag = name[len("correlated_weights_"):-len(".txt")]      # p_.._sig_.._s_N
        p_sig, s = tag.rsplit("_s_", 1)
        (pkl,) = glob.glob(f"{tmp_dir}/mydata_*_{p_sig}_cycles_*_s_{s}")
        with open(pkl, "rb") as f:
            mydata = pickle.load(f)

        # Single-fault outcomes of this circuit (cached across files).
        circuit = mydata["num_cycles"] * mydata["cycle"]
        ckey = repr(circuit)
        if ckey not in patterns_cache:
            patterns_cache[ckey] = fault_patterns(
                circuit, mydata["lin_order"], mydata["data_qubits"], simulate_circuitX)
        patterns = patterns_cache[ckey]

        rates = mydata["error_rates"]
        cnot_rates = mydata.get("cnot_rates") or {}
        n = len(mydata["data_qubits"])

        # Group outcomes by location: exclusive within a location, independent across.
        by_location = {}
        for t, key, kind, x in patterns:
            q = outcome_prob(key, kind, rates, cnot_rates)
            by_location.setdefault(t, []).append((q, x))

        # Pairs to compute, in the same order as the input file.
        pairs = [parse_pair(l)[:2] for l in open(wpath) if l.startswith("(")]
        I = np.array([i - 1 for i, _ in pairs])        # 0-based qubit indices
        J = np.array([j - 1 for _, j in pairs])

        # Products over locations of (1 - 2a) and (1 - 2b) from the formulas above.
        prod_single = np.ones(n)
        prod_xor = np.ones(len(pairs))
        for outcomes in by_location.values():
            a = np.zeros(n)                            # P(location flips qubit i)
            b = np.zeros(len(pairs))                   # P(location flips exactly one of i, j)
            for q, x in outcomes:
                a += q * x
                b += q * (x[I] ^ x[J])
            prod_single *= 1 - 2 * a
            prod_xor *= 1 - 2 * b

        P = (1 - prod_single) / 2                      # single-qubit marginals P_i
        P_xor = (1 - prod_xor) / 2                     # P(exactly one of i, j fails)
        P11 = (P[I] + P[J] - P_xor) / 2                # both fail

        # Same file layout as the sampling method: singles first, then pairs.
        w_out = [f"{i + 1}:{P[i]}" for i in range(n)]
        j_out = list(w_out)
        for (i, j), p11 in zip(pairs, P11):
            p10, p01, p00 = joint_probs(P[i - 1], P[j - 1], p11)
            w_out.append(f"({i},{j}):{p11}")
            j_out.append(f"({i},{j}):{coupling(p11, p10, p01, p00, eps)}")

        write_lines(os.path.join(w_dir, name), w_out)
        write_lines(os.path.join(j_dir, name), j_out)
        print(f"{len(pairs)} edges -> {os.path.join(j_dir, name)}")






# --------------------------------------------------------------------------
# Old definition: J_ij = log(P_ij / (P_i P_j)), kept for comparison
# --------------------------------------------------------------------------

def J_ij_old(base, shots=1_000_000, smoothing=1.0):
    """Older, simpler coupling (the former J_ij_calculation.py):

        J_ij = log( (P_ij + eps) / (P_i * P_j + eps) ),   eps = smoothing / shots

    This compares P_ij with what independent qubits would give (P_i * P_j).
    It is not the log-odds ratio used by J_ij_sampling / J_ij_exact.

    smoothing is add-c count smoothing in probability space: eps > 0 keeps J_ij
    finite for pairs that were never seen, pulling them toward J = 0.

    Reads  {base}/correlated_weights_sampling/correlated_weights_p_*.txt
    Writes {base}/correlated_weights(couplings)_old/  (a separate folder, so it
           never overwrites the J_ij_sampling output)"""
    eps = smoothing / shots

    in_dir = f"{base}/correlated_weights_sampling"
    out_dir = f"{base}/correlated_weights(couplings)_old"
    os.makedirs(out_dir, exist_ok=True)

    paths = sorted(glob.glob(f"{in_dir}/correlated_weights_p_*.txt"))
    if not paths:
        raise SystemExit(f"No correlated_weights files in {in_dir}")

    for path in paths:
        lines = [l.strip() for l in open(path) if l.strip()]

        # Single-qubit marginals P_i, keyed by qubit number.
        single = {int(l.split(":")[0]): float(l.split(":")[1])
                  for l in lines if not l.startswith("(")}

        out = []
        for line in lines:
            if not line.startswith("("):
                out.append(line)                    # single-qubit line: unchanged
                continue
            i, j, p_ij = parse_pair(line)
            j_ij = math.log((p_ij + eps) / (single[i] * single[j] + eps))
            out.append(f"({i},{j}):{j_ij}")

        write_lines(os.path.join(out_dir, os.path.basename(path)), out)
        print(f"{os.path.basename(path)} -> {out_dir}")

















# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute J_ij couplings.")
    parser.add_argument("method", choices=["sampling", "exact", "old"])
    parser.add_argument("--base", default=os.environ.get("BASE"),
                        help="data folder (default: $BASE)")
    parser.add_argument("--shots", type=int, default=1_000_000,
                        help="Monte Carlo shots used for the marginals (sets eps=1/shots)")
    parser.add_argument("--smoothing", type=float, default=1.0,
                        help="old only: count smoothing c, eps = c / shots")
    parser.add_argument("--tmp-dir", default="TMP",
                        help="exact only: folder with the mydata_* pickles")
    parser.add_argument("files", nargs="*",
                        help="sampling only: explicit input files (default: all in base)")
    args = parser.parse_args()

    if not args.base:
        parser.error("give --base <folder> or set the BASE environment variable")

    if args.method == "sampling":
        J_ij_sampling(args.base, args.shots, args.files or None)
    elif args.method == "old":
        J_ij_old(args.base, args.shots, args.smoothing)
    else:
        J_ij_exact(args.base, args.shots, args.tmp_dir)
