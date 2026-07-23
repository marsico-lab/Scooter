import pickle
import pandas as pd
import os
import numpy as np
import sys
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
import itertools as itt
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List, Tuple, Union
import pyBigWig as pbw
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import Levenshtein
from collections import defaultdict
from scipy.spatial.distance import squareform
import logomaker
from scipy.signal import find_peaks
import concurrent.futures
from scipy.stats import ttest_ind, mannwhitneyu
import seaborn as sns
import scipy.stats as stats
from collections import Counter
from pathlib import Path
import copy
import logging
from typing import List, Any, Dict, Optional
from sklearn.metrics import pairwise_distances
from sklearn.cluster import AgglomerativeClustering
from typing import List, Any, Dict
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.impute import SimpleImputer
import random
random.seed(1234)

sns.set_theme(
    context="paper",      
    style="white",        
    font="Arial",
    rc={
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)
sns.set_context("paper", rc={"font.size":20,"axes.titlesize":20,"axes.labelsize":20})   



import matplotlib as mpl
mpl.rcParams['svg.fonttype'] = 'none'

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 20,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,

    "lines.linewidth": 2,
    "lines.markersize": 6,

    "axes.linewidth": 1,
    "axes.grid": False,

    "figure.dpi": 100,
    "savefig.dpi": 300,
    "figure.autolayout": False,
    "savefig.bbox": "tight",

    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
})

# ---------- Pandas plotting ----------
pd.options.plotting.backend = "matplotlib"



#############################################################################################################
############################# Data loading ##################################################################
#############################################################################################################


def pickle2df(path):
    with open(path, 'rb') as handle:
        data = pickle.load(handle)
    return data

def merge_data_and_attmaps(attmaps,df,tested_genes_file,seq_col,transcript_col):
    corrected_attmaps = []
    index = 0

    tested_genes = []
    with open(tested_genes_file,"r") as f:
        for line in tqdm(f.readlines(),total=attmaps.shape[0]):
            line=line.strip()
            #seq_length = len(df[df["transcript_ID"]==line][seq_col].tolist()[0])
            seq_length = len(df[df[transcript_col]==line][seq_col].tolist()[0])
            corrected_attmaps.append(attmaps[index][-seq_length:])
            tested_genes.append(line)
            index +=1
            
    assert index == len(attmaps)

    df = df[df[transcript_col].isin(tested_genes)]
    
    df["structure_attmaps"]=corrected_attmaps

    # sanity check
    for _,row in df.iterrows():
        assert len(row[seq_col])==len(row["structure_attmaps"])

    return df

def prepare_attrib_map(m,masking_value=1234):
    """
    Replaces NaNs and masking value with 0.0
    """
    return [x if not np.isnan(x) and x!=masking_value else 0.0 for x in m]

def reverse_sign_in_list(l):
    return [x*-1 for x in l]

def remove_padding(attrib_map):
    """
    Removes zero-padding from attribution map
    Starts from 5' end, stops once the first base is not zero
    """
    # get index when non-zero values begin
    for index, sub in enumerate(attrib_map):
        if np.sum(sub) != 0:
            # return the rest
            return attrib_map[index:]
        
        
#############################################################################################################
################################ Peak calling ###############################################################
#############################################################################################################
    

def top_x_percent(l,percentage = 0.10):
    """
    Takes a list
    Returns last value that still is in the top percentage
    """
    if l==[]:
        return 0.0
    size = len(l)
    top_x_percent_count = int(np.ceil(size*percentage))
    return np.min(sorted(l,reverse=True)[:top_x_percent_count])

def get_flanked_signal(signal,peak,flank):
    start = peak-flank
    if start < 0:
        start = 0
    end = peak+flank+1
    if end>len(signal):
        end = len(signal)

    try:
        result =  signal[start:end]
    except:
        assert False, print(peak,flank,start,end)
        
    return result

def get_valid_peaks(sig,pos_threshold=0.0,neg_threshold = -0.000000001,adjust_peak_position=True,peak_window=0, verbose=False):
    """
    adjust_peak_position: Moving index 2 bases up to be in center of 5 base window that was used to calculate the peak height
    
    peak window: If 0, peak height is just the attribution signal at the top of the peak
    Otherwise, we flank the top of the peak with peak_window bases and calculate the peak height as the average attribution
    within that window. This is to account for possible nearby peaks that have the opposite effect. E.g. next to our positive peak
    there is a negative one. Therefore, the whole window is not really doing much since both peaks neutralize each other.
    This peak would then be penalized with a lower calculated height
    """

    assert neg_threshold <0
    
    peaks, _ = find_peaks(sig)
    pos_peaks = [sig[x] for x in peaks if sig[x]>0 and sig[x]>0]
    pos_indices = [x for x in peaks if sig[x]>0 and sig[x]>0]

    if verbose:
        print(pos_peaks)
        print(pos_indices)
        plt.plot(sig)
        plt.plot(pos_indices, sig[pos_indices], "x")
        plt.show()
    
    # Negative peaks
    peaks, _ = find_peaks(reverse_sign_in_list(sig))
    neg_peaks = [sig[x] for x in peaks if sig[x]<0 and sig[x]<0]
    neg_indices = [x for x in peaks if sig[x]<0 and sig[x]<0]

    if verbose:
        print(neg_peaks)
        plt.plot(reverse_sign_in_list(sig))
        plt.plot(peaks, reverse_sign_in_list(sig[peaks]), "x")
        plt.show()

    if peak_window!=0:
        assert peak_window > 0
        pos_peaks = [np.mean(get_flanked_signal(sig,x,flank=peak_window)) for x in pos_indices]
        neg_peaks = [np.mean(get_flanked_signal(sig,x,flank=peak_window)) for x in neg_indices]
    
    # Thresholding of peaks
    assert len(pos_indices)==len(pos_peaks)
    assert len(neg_indices)==len(neg_peaks)

    pos_indices = [x for index, x in enumerate(pos_indices) if pos_peaks[index]>=pos_threshold]
    pos_peaks = [x for x in pos_peaks if x>=pos_threshold]

    neg_indices = [x for index, x in enumerate(neg_indices) if neg_peaks[index]<=neg_threshold]
    neg_peaks = [x for x in neg_peaks if x<=neg_threshold]

    # +2 for each peak index
    if adjust_peak_position:
        pos_indices = [x+2 if x<=len(sig) else len(sig) for x in pos_indices]
        neg_indices = [x+2 if x<=len(sig) else len(sig) for x in neg_indices]

    assert len(pos_indices)==len(pos_peaks)
    assert len(neg_indices)==len(neg_peaks)
    
    return pos_peaks,neg_peaks,pos_indices,neg_indices

def extract_kmer_from_peak_index(index,seq,struct,peak_flank):

    assert len(seq)==len(struct)
    assert index < len(seq)
    
    left_padding_needed = 0
    right_padding_needed = 0
    
    start = index-peak_flank
    if start < 0:
        left_padding_needed = start*-1
        start = 0
    
    end = index + peak_flank
    
    if end > len(seq):
        right_padding_needed = (len(seq)-end)*-1
    
    seq_kmer = "N"*left_padding_needed+seq[start:end]+"N"*right_padding_needed
    
    assert len(seq_kmer)==peak_flank*2,len(seq_kmer)

    return seq_kmer, [-2]*left_padding_needed+struct[start:end]+[-2]*right_padding_needed

def flatten_list(l):
    result = []
    for x in l:
        result+=x
    return result

def flatten_peak_list(l):
    """
    Flattens list, but adds positional index
    """
    result = []
    for index, x in enumerate(l):
        if x==[]:
            continue
        for y in x:
            result.append([index]+[y])

    return result

#############################################################################################################
################# Clustering ################################################################################
#############################################################################################################


def save_cluster_metainfo(metainfo,outfile_name):
    return np.save(outfile_name,np.array(metainfo))

def edit_distance(u,v):
    return Levenshtein.distance(u,v)

def plot_cluster(strings_list):
    result = struct2onehot(strings_list[0])
    for s in strings_list[1:]:
        result+=struct2onehot(strings_list[0])
    f=KiloMetaMotif.plot_motif(result, ylab = 'Occupancy', title=f'Cluster size: {len(strings_list)}',sigma=["H","S","I","M","F","T"])
    plt.show()

def get_bin(pos,seq_len):
    percentile = pos/seq_len
    if percentile <=0.1:
        return [1,0,0,0,0,0,0,0,0,0]
    elif percentile <=0.2:
        return [0,1,0,0,0,0,0,0,0,0]
    elif percentile <=0.3:
        return [0,0,1,0,0,0,0,0,0,0]
    elif percentile <=0.4:
        return [0,0,0,1,0,0,0,0,0,0]
    elif percentile <=0.5:
        return [0,0,0,0,1,0,0,0,0,0]
    elif percentile <=0.6:
        return [0,0,0,0,0,1,0,0,0,0]
    elif percentile <=0.7:
        return [0,0,0,0,0,0,1,0,0,0]
    elif percentile <=0.8:
        return [0,0,0,0,0,0,0,1,0,0]
    elif percentile <=0.9:
        return [0,0,0,0,0,0,0,0,1,0]
    else:
        return [0,0,0,0,0,0,0,0,0,1]

def hierarchical_kmer_clustering(
    strings_list,
    info_list,
    min_support = 10,
    max_d = 5.0,
    show_plots = False,
):
    """
    Hierarchical clustering of kmers with optional per-kmer metadata.

    Parameters
    ----------
    strings_list : list of str
        Kmers to cluster.
    info_list : list of Any, optional
        Extra info aligned with `strings_list` (same length & order).
    min_support : int
        Minimum cluster size to visualize via `plot_cluster`.
    max_d : float
        Distance threshold for cutting the dendrogram (criterion='distance').
    show_plots : bool
        Whether to render dendrogram and support histogram.

    Returns
    -------
    clustered_strings : List[List[str]]
        Clusters of kmers, sorted by size (largest first).
    clustered_infos : List[List[Any]]
        Per-cluster lists of the corresponding `info_list` entries,
        aligned with `clustered_strings` (same outer/inner structure).
        If `info_list` was None, this will be a same-shaped list of `None`s.
    """
    if not strings_list:
        return [], []

    if info_list is not None and len(info_list) != len(strings_list):
        raise ValueError("info_list must have the same length as strings_list.")

    n = len(strings_list)

    print("Calculating distance matrix...")
    # Build condensed distance vector (length n*(n-1)/2)
    condensed = []
    for i in tqdm(range(n - 1)):
        xi = strings_list[i]
        for j in range(i + 1, n):
            d = edit_distance(xi, strings_list[j])
            condensed.append(d)

    
    # For dendrogram labeling convenience we can also build a square form,
    # but linkage() accepts the condensed vector directly.
    print("Performing linkage clustering...")
    linked = linkage(condensed, method='average')

    if show_plots:
        plt.figure(figsize=(8, 4))
        dendrogram(linked,
                   labels=strings_list,
                   distance_sort='ascending',
                   show_leaf_counts=True)
        plt.title('Hierarchical Clustering Dendrogram')
        plt.xlabel('Strings')
        plt.ylabel('Edit Distance')
        plt.tight_layout()
        plt.show()

    # Flat clusters at distance threshold
    cluster_labels = fcluster(linked, max_d, criterion='distance')

    # Group strings (and infos) by cluster label
    clusters_str = defaultdict(list)
    clusters_info = defaultdict(list)
    for lbl, s in zip(cluster_labels, strings_list):
        clusters_str[lbl].append(s)
    if info_list is not None:
        for lbl, info in zip(cluster_labels, info_list):
            clusters_info[lbl].append(info)
    else:
        for lbl in clusters_str:
            clusters_info[lbl] = [None] * len(clusters_str[lbl])

    # Convert to lists and sort clusters by size (desc)
    clustered_strings = list(clusters_str.values())
    clustered_infos = [clusters_info[lbl] for lbl in clusters_str.keys()]

    # sort both lists together by size
    order = np.argsort([-len(c) for c in clustered_strings])
    clustered_strings = [clustered_strings[i] for i in order]
    clustered_infos   = [clustered_infos[i]   for i in order]

    print("Amount of clusters:", len(clustered_strings))

    if show_plots:
        plt.figure()
        plt.hist([len(x) for x in clustered_strings], bins='auto')
        plt.title("Distribution of support (size of cluster)")
        plt.xlabel("Cluster size")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.show()
    
        print("Clusters:")
        for cluster, info_cluster in zip(clustered_strings, clustered_infos):
            if len(cluster) >= min_support:
                # Your existing visualization for sequences
                plot_cluster(cluster)
                # If you also want to inspect infos:
                # print("Info examples:", info_cluster[:5])

    return clustered_strings, clustered_infos

def RNAseq2onehot(sequence):
    nuc_dict = {'A':[1.0,0.0,0.0,0.0],'C':[0.0,1.0,0.0,0.0],'G':[0.0,0.0,1.0,0.0], 
                            'U':[0.0,0.0,0.0,1.0], 'T':[0.0,0.0,0.0,1.0], 
                            'N':[0.0,0.0,0.0,0.0]}
    return np.array([nuc_dict[base] for base in sequence])

def boxplot_with_stats(l1, l2, test='mannwhitney', labels=('Group 1', 'Group 2'), title='Group Comparison', ylabel=None, ax=None,subsample=False):
    """
    Compares significances between two lists of values
    Optional: Subsamples from one group to have a balanced comparison
    """
    if subsample:
        if len(l1)==len(l2):
            pass
        elif len(l1)>len(l2):
            l1 = random.sample(l1,len(l2))
        elif len(l1)<len(l2):
            l2 = random.sample(l2,len(l1))
            
    mean_diff = np.mean(l1)-np.mean(l2)

    title = title + "\n Mean difference: " + str((round(mean_diff,3))*-1)
    
    if test == 'ttest':
        stat, p = ttest_ind(l1, l2, equal_var=False)
    else:
        stat, p = mannwhitneyu(l1, l2, alternative='two-sided')

    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'

    data = l1 + l2
    groups = [labels[0]] * len(l1) + [labels[1]] * len(l2)

    sns.boxplot(x=groups, y=data, ax=ax)
    
    sns.stripplot(
        x=groups,
        y=data,
        color="black",
        alpha=0.5,
        jitter=True,
        ax=ax,
        zorder=10,
        rasterized=True,
        )

    y_max = max(max(l1), max(l2))
    y_min = min(min(l1), min(l2))
    height = y_max + (y_max - y_min) * 0.1
    line_height = height + 0.05 * (y_max - y_min)
    ax.plot([0, 0, 1, 1], [height, line_height, line_height, height], lw=1.5, c='k')
    ax.text(0.5, line_height + 0.02 * (y_max - y_min), sig,
            ha='center', va='bottom', fontsize=14)

    if title:
        ax.set_title(title,fontsize=20)
    if ylabel:
        ax.set_ylabel(ylabel)
    
    sns.despine(ax=ax)
    ax.tick_params(axis='both', labelsize=20)

def plot_motif(motif_array, sigma=['A', 'C', 'G', 'U'], ax=None, title=None, title_x=.50, title_y=1.05, ylab=None,plot_IC=True):

    df = pd.DataFrame(motif_array, columns=sigma)

    if plot_IC:
        info_mat = logomaker.transform_matrix(df, 
                                          from_type='counts', 
                                          to_type='information')
    else:
        info_mat = df
    
    
    if sigma==['A', 'C', 'G', 'U']:
        logomaker.Logo(info_mat, ax=ax)
    else:
        logomaker.Logo(info_mat, ax=ax, color_scheme='dmslogo_funcgroup')

    if ax!=None:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
    if title is not None:
        ax.set_title(title, x=title_x, y=title_y, fontsize=20)

    if ylab is not None:
        ax.set_ylabel(ylab, fontsize=16)
    if ax!=None:
        ax.set_xticks([])

def motif_position_plot(motif, data, seq_col, ax):
    binned_positions = np.zeros((10,))
    
    for x in motif.metainfo:
        x = tuple2int(x)
        seq_len = len(data.iloc[x[2]][seq_col])
        pos_vector = get_bin(x[0], seq_len)
        binned_positions += pos_vector

    ax.set_xlabel(seq_col, fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.plot(binned_positions)
    ax.set_title("Motif location across sequence", fontsize=13)

def plot_metric_distribution(motif, data, metric_col, ax):
    metric_all_data = data[metric_col].tolist()
    gene_indices = [tuple2int(x)[2] for x in motif.metainfo]
    metric_motif = data[data.index.isin(gene_indices)][metric_col].tolist()
    metric_no_motif = data[~data.index.isin(gene_indices)][metric_col].tolist()
    
    boxplot_with_stats(metric_no_motif, metric_motif, labels=("Without motif", "With motif"), 
                       ylabel="TE", title="TE based on motif occurrence", ax=ax,subsample=True)

def statistical_comparison_of_two_lists(l1, l2, test='mannwhitney'):
    if test == 'ttest':
        stat, p = ttest_ind(l1, l2, equal_var=False)
    else:
        stat, p = mannwhitneyu(l1, l2, alternative='two-sided')
    return p<0.05

def plot_sequence_logo_around_motif(motif, data, seq_col, ax):
    sequence_logo = np.zeros((19, 4))

    for x in motif.metainfo:
        x = tuple2int(x)
        sequence_kmer = data.iloc[x[2]][seq_col][x[0]:x[1]]
        sequence_logo += RNAseq2onehot("N" * 7 + sequence_kmer + "N" * 7)

    df = pd.DataFrame(sequence_logo, columns=['A', 'C', 'G', 'U'])
    logomaker.Logo(df, ax=ax)
    ax.set_title("Sequence logo around motif", fontsize=13)


def plot_motif_panel(motif, data, seq_col='sequence', metric_col='rl', filename='motif_panel.png',motif_plot_title=""):
    fig, axs = plt.subplots(2, 2, figsize=(12, 8),sharey=True)

    # Top left: motif logo
    plot_motif(motif_array=motif.pwm, ax=axs[0, 0], title=motif_plot_title,sigma=["H","S","I","M","F","T"])

    # Top right: sequence logo around motif
    plot_sequence_logo_around_motif(motif, data, seq_col, ax=axs[0, 1])

    # Bottom left: motif position along sequence
    motif_position_plot(motif, data, seq_col, ax=axs[1, 0])

    # Bottom right: metric distribution
    plot_metric_distribution(motif, data, metric_col=metric_col, ax=axs[1, 1])

    plt.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.show()

def normalize_reactivities(seq,struct,norm_factors_dict = {"A":0.24400000274181366,
                                                         "C":0.05249999836087227,
                                                         "G":0.13099999725818634,
                                                         "U":0.16200000047683716,
                                                          "N":0.0}):
    """
    Subtracting reactivities by norm factors, depending on base
    This way, we can see if reactivities are higher or lower "than expected"
    depending on the given base
    """
    result = []
    struct = [np.nan if x==-2 else x for x in struct]
    assert len(seq)==len(struct)
    assert all([x>=0 or np.isnan(x) for x in struct]),struct
    for index in range(len(seq)):
        norm_fact = norm_factors_dict[seq[index]]
        result.append(struct[index]-norm_fact)

    return result

def get_normalized_base_reactivity_counts(seq_list,struct_list,norm_factors_dict = {"A":0.24400000274181366,
                                                         "C":0.05249999836087227,
                                                         "G":0.13099999725818634,
                                                         "U":0.16200000047683716,
                                                          "N":0.0}):
    A_reacts = []
    C_reacts = []
    G_reacts = []
    U_reacts = []
    assert len(seq_list)==len(struct_list)
    for index in range(len(seq_list)):

        # Only sequences with high GC content
        # if gc_fraction(seq_list[index])<0.75:
        #     continue
        
        for base_index in range(len(seq_list[index])):

            base = seq_list[index][base_index]
            base_react = struct_list[index][base_index]
            if base=="A":
                A_reacts.append(base_react)
            elif base=="C":
                C_reacts.append(base_react)
            elif base=="G":
                G_reacts.append(base_react)
            elif base=="U":
                U_reacts.append(base_react)

    return round(np.median([x for x in A_reacts if not np.isnan(x)])-norm_factors_dict["A"],3),\
            round(np.median([x for x in C_reacts if not np.isnan(x)])-norm_factors_dict["C"],3),\
            round(np.median([x for x in G_reacts if not np.isnan(x)])-norm_factors_dict["G"],3),\
            round(np.median([x for x in U_reacts if not np.isnan(x)])-norm_factors_dict["U"],3)


def analyse_cluster(cluster,meta,data_df,seq_col,peak_window,outfile=None,min_support=10,normalize_reacts=True):
    """
    cluster=pos_clusters[0]
    meta=pos_cluster_metainfo[0]
    data_df = data
    seq_col=SEQ_COL
    min_support=10
    outfile=None
    """
    support = len(cluster)
    
    if support<min_support:
            return
    
    sequence_logo = np.zeros((len(cluster[0]),4))
    binned_positions = np.zeros((10,))
    reactivities = []
    
    for k,m in zip(cluster,meta):
        sequence_kmer = k
        sequence_logo+=RNAseq2onehot(sequence_kmer)
        binned_positions+=get_bin(m[1],len(data_df.iloc[m[0]][seq_col]))
        s,st = extract_kmer_from_peak_index(m[1]+4,data_df.iloc[m[0]][seq_col],data_df.iloc[m[0]][seq_col+"_struct"],peak_flank=peak_window)
        if normalize_reacts:
            st = normalize_reactivities(s,st)
        reactivities.append(st)
    cluster_indices = [m[0] for m in meta]
    rl_motif = []
    rl_no_motif = []
    for index, x in enumerate(data_df.rl.tolist()):
        if index in cluster_indices:
            rl_motif.append(x)
        else:
            rl_no_motif.append(x)
    
    # We don't plot insignificant motifs
    test_sig = statistical_comparison_of_two_lists(rl_no_motif, rl_motif)
    
    if not test_sig:
        return
    
    fig, axs = plt.subplots(4, 1, figsize=(12, 10))
        
    # Top right: sequence logo around motif
    plot_motif(motif_array=sequence_logo, ax=axs[0], title="",sigma=["A","C","G","U"])
    # plot_sequence_logo_around_motif(motif, data, seq_col, ax=axs[0, 1])
    
    axs[1].plot(get_median_signal(reactivities))
    
    axs[2].plot(binned_positions)
    
    boxplot_with_stats(rl_no_motif, rl_motif, labels=("Without motif", "With motif"), 
                           ylabel="TE", title="TE based on motif occurrence", ax=axs[3],subsample=True)
    
    plt.tight_layout()
    if outfile is not None:
        plt.savefig(outfile, dpi=300)
    plt.show()

def plot_struct_kmer_average(kmers):
    if len(kmers)==0:
        return
    structure_logo = np.zeros((len(kmers[0]),6))
    for x in kmers:
        structure_logo+=struct2onehot(x)
    fig,ax = plt.subplots(1)
    plot_motif(motif_array=structure_logo, ax=ax, title=None,sigma=["H","S","I","M","F","T"],plot_IC=False)
    plt.show()

def load_an_merge_data_and_attrib_maps(attrib_maps,data,tested_genes,seq_col):
    if "HEK" in data:
        transcript_col = "transcript_ID"
    else:
        transcript_col = "ENSEMBL"
    
    attmaps = np.load(attrib_maps)
    
    data = pickle2df(data)
    
    data = merge_data_and_attmaps(attmaps,data,tested_genes,seq_col,transcript_col)
    
    data = data.reset_index()

    data["structure_attmaps"] = data["structure_attmaps"].apply(lambda x: prepare_attrib_map(x))

    return data


def plot_sequence_logo_from_input_list(input_list):
    sequence_logo = np.zeros((len(input_list[0][0]),4))
    for inp in input_list:
        sequence_logo+=RNAseq2onehot(inp[0])

    fig,ax = plt.subplots(1,1)
    plot_motif(motif_array=sequence_logo, ax=ax, title="",sigma=["A","C","G","U"],plot_IC=False)
    plt.show()

def plot_sequence_logo(seq_list):
    sequence_logo = np.zeros((len(seq_list[0]),4))
    for inp in seq_list:
        sequence_logo+=RNAseq2onehot(inp)

    fig,ax = plt.subplots(1,1)
    plot_motif(motif_array=sequence_logo, ax=ax, title="",sigma=["A","C","G","U"],plot_IC=False)
    plt.show()

def remove_nans_from_list(l,return_mean_and_std=True):
    result = [x for x in l if not np.isnan(x)]
    # if np.mean(result)<0:
    #     print(l)
    if return_mean_and_std:
        if result==[]:
            return np.nan,np.nan
        else:
            return np.mean(result),np.std(result)
    else:
        return result

def plot_structure_signal(signal_list):
    mean_signal = []
    std_signal = []
    
    for x in np.array(signal_list).T:
        m,s = remove_nans_from_list(x)
        mean_signal.append(m)
        std_signal.append(s)
    
    plt.figure()
    plt.plot([x for x in range(len(mean_signal))],mean_signal, alpha=0.5, linewidth = 4.0)
    plt.fill_between([x for x in range(len(mean_signal))],np.array(mean_signal)-np.array(std_signal), np.array(mean_signal)+np.array(std_signal), alpha=0.4)
    plt.xlabel("Peak")
    plt.ylabel("Reactivities")
    plt.show()

def plot_both_mean_signals(l1,l2):
    mean_signal1 = []
    mean_signal2 = []
    
    for x in np.array(l1).T:
        m,s = remove_nans_from_list(x)
        mean_signal1.append(m)

    for x in np.array(l2).T:
        m,s = remove_nans_from_list(x)
        mean_signal2.append(m)

    plt.figure()
    plt.plot(mean_signal1,label="Positive")
    plt.plot(mean_signal2,label="Negative")
    plt.legend()
    plt.show()


def padding2nan(structure_signal,padding_value=-2.0):
    return [x if x!=padding_value else np.nan for x in structure_signal]


def analyze_and_visualize_motif(motif,data_df,seq_col,min_support=10,peak_window=3):
    support = motif.support
    
    if support<min_support:
        return
    
    actual_sequence_kmers = []
    actual_structure_kmers = []
    cluster_indices = []
    sequence_logo = motif.pwm
    
    for x in motif.metainfo:
        x = x[1:-1].split(", ")
        
        datapoint_index = int(x[0])

        seq_index = int(x[1])
        
        cluster_indices.append(datapoint_index)

        seq,struct = extract_kmer_from_peak_index(seq_index,data_df.iloc[datapoint_index][seq_col],data_df.iloc[datapoint_index][seq_col+"_struct"],peak_flank=peak_window)
        
        actual_sequence_kmers.append(seq)
        actual_structure_kmers.append(struct)
    
    rl_motif = []
    rl_no_motif = []
    for index, x in enumerate(data_df.rl.tolist()):
        if index in cluster_indices:
            rl_motif.append(x)
        else:
            rl_no_motif.append(x)
    
    # We don't plot insignificant motifs
    test_sig = statistical_comparison_of_two_lists(rl_no_motif, rl_motif)
    #if not test_sig:
    #    return
    
    # print("Most common sequences")
    # print(Counter(actual_sequence_kmers).most_common(3))
    # print("Normalized base reactivity counts: ",get_normalized_base_reactivity_counts(actual_sequence_kmers,actual_structure_kmers))
    
    fig, axs = plt.subplots(2, 1, figsize=(8, 8))
        
    # Top left: motif logo
    plot_motif(motif_array=sequence_logo, ax=axs[0], title="Support: "+str(support),sigma=["A","C","G","U"],plot_IC=False)
    
    boxplot_with_stats(rl_no_motif, rl_motif, labels=("Without motif", "With motif"), 
                           ylabel="TE", title="TE difference: ", ax=axs[1],subsample=True)
    
    plt.tight_layout()
    # if outfile is not None:
    #     plt.savefig(outfile, dpi=300)
    plt.show()

def top_kmers(seqs, k=3):
    """
    Given a list of RNA sequences (ACGU) and an integer k,
    compute all k-mers across sequences and return the top
    3 most frequent k-mers as a comma-separated string.

    Example output: "AUG,GUU,GCG"
    """
    counts = Counter()
    
    for seq in seqs:
        seq = seq.upper().replace("T", "U")  # normalize just in case
        for i in range(len(seq) - k + 1):
            kmer = seq[i:i+k]
            counts[kmer] += 1

    top3 = [kmer for kmer, _ in counts.most_common(3)]
    return ",".join(top3)


def cluster_low_reactivity_peaks(neg_struct_kmers,neg_struct_meta,data,
                                SEQ_COL,norm_factors_dict,norm_factors_dicts_bins,PEAK_WINDOW,save_pwm_to):
    """
    Takes structures and metainfo of peaks and clusters them
    """
    low_react_struct = []
    low_react_meta = []

    for x in tqdm(range(len(neg_struct_meta))):
        med_react = np.median(neg_struct_kmers[x])
        if not np.isnan(med_react) and med_react<=0.05:
            low_react_struct.append(neg_struct_kmers[x])
            low_react_meta.append(neg_struct_meta[x])

    analyze_and_visualize_shape_motif(low_react_struct,
                                      low_react_meta,
                                      data,SEQ_COL,norm_factors_dict,norm_factors_dicts_bins,
                                          peak_window=PEAK_WINDOW,min_support=0,save_pwm_to=save_pwm_to)

def cluster_high_reactivity_peaks(neg_struct_kmers,neg_struct_meta,data,
                                SEQ_COL,norm_factors_dict,norm_factors_dicts_bins,PEAK_WINDOW,save_pwm_to):
    """
    Takes structures and metainfo of peaks and clusters them
    """
    low_react_struct = []
    low_react_meta = []

    for x in tqdm(range(len(neg_struct_meta))):
        med_react = np.median(neg_struct_kmers[x])
        if not np.isnan(med_react) and med_react>=0.05:
            low_react_struct.append(neg_struct_kmers[x])
            low_react_meta.append(neg_struct_meta[x])

    analyze_and_visualize_shape_motif(low_react_struct,
                                      low_react_meta,
                                      data,SEQ_COL,norm_factors_dict,norm_factors_dicts_bins,
                                          peak_window=PEAK_WINDOW,min_support=0,save_pwm_to=save_pwm_to)

def analyze_and_visualize_shape_motif(signals,meta,data_df,seq_col,norm_factors_dict,norm_factors_dicts_bins,min_support=10,peak_window=3,save_to=None,save_pwm_to=None):
    """
    Generalized function
    """
    support = len(signals)
    
    if support<min_support:
        return
    
    actual_sequence_kmers = []
    actual_structure_kmers = []
    normalized_structure_kmers = []
    
    cluster_indices = []
    sequence_logo = np.zeros((len(signals[0]),4))
    binned_positions = np.zeros((10,))

    mean_signal = []
    std_signal = []
        
    for x in np.array(signals).T:
        m,s = remove_nans_from_list(x)
        mean_signal.append(m)
        std_signal.append(s)
    
    for x in meta:
        
        datapoint_index = int(x[0])

        seq_index = int(x[1])
        
        cluster_indices.append(datapoint_index)

        seq,struct = extract_kmer_from_peak_index(seq_index,data_df.iloc[datapoint_index][seq_col],data_df.iloc[datapoint_index][seq_col+"_struct"],peak_flank=peak_window)
        
        
        positional_bin = get_bin(seq_index,len(data_df.iloc[datapoint_index][seq_col]))
        binned_positions+=positional_bin
                
        actual_sequence_kmers.append(seq)
        actual_structure_kmers.append(struct)
        
        #norm_factors_dicts_bins[np.argmax(positional_bin)]
        
        # normalized_structure_kmers.append(normalize_reactivities(seq,struct,norm_factors_dicts_bins[np.argmax(positional_bin)]))
        normalized_structure_kmers.append(normalize_reactivities(seq,struct,norm_factors_dict))

        sequence_logo+=RNAseq2onehot(seq)
        
    mean_signal_norm = []
    std_signal_norm = []
        
    for x in np.array(normalized_structure_kmers).T:
        m,s = remove_nans_from_list(x)
        mean_signal_norm.append(m)
        std_signal_norm.append(s)
        
    rl_motif = []
    rl_no_motif = []
    for index, x in enumerate(data_df.rl.tolist()):
        if index in cluster_indices:
            rl_motif.append(x)
        else:
            rl_no_motif.append(x)
    
    # We don't plot insignificant motifs
    test_sig = statistical_comparison_of_two_lists(rl_no_motif, rl_motif)
    #if not test_sig:
    #    return
    
    print("Most common sequences")
    print(Counter(actual_sequence_kmers).most_common(3))
    print("Normalized base reactivity counts: ",get_normalized_base_reactivity_counts(actual_sequence_kmers,actual_structure_kmers,norm_factors_dict=norm_factors_dict))
    
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))

    ax[0][0].fill_between([x for x in range(len(mean_signal_norm))],np.array(mean_signal_norm)-np.array(std_signal_norm), np.array(mean_signal_norm)+np.array(std_signal_norm), alpha=0.4)
    ax[0][0].plot([x for x in range(len(mean_signal_norm))],mean_signal_norm, alpha=0.5, linewidth = 4.0,label="Normalized reactivities (difference to average)")
    ax[0][0].plot([x for x in range(len(mean_signal_norm))],[0.0 for x in range(len(mean_signal_norm))], alpha=0.5, linewidth = 4.0,linestyle="--",label="Baseline (average reactivity)")
    ax[0][0].legend(fontsize=11)
    ax[0][0].set_xlabel("Bases in cluster",fontsize=20)
    ax[0][0].set_ylabel("Delta reactivities",fontsize=20)
    #ax[0][0].set_title(f"Support: {support} \n Normalized base reactivities (difference to average)\n (A,C,G,U): {norm_reacts}",fontsize=15)
    ax[0][0].set_title(f"Support: {support}",fontsize=20)
    
    mean_signal = []
    std_signal = []
    
    for x in np.array(signals).T:
        m,s = remove_nans_from_list(x)
        mean_signal.append(m)
        std_signal.append(s)
   
    # Top left: motif logo

    top3_kmers = top_kmers(actual_sequence_kmers)
    
    # plot_motif(motif_array=sequence_logo, ax=ax[1][1], title=f"Underlying sequence context\n Top 3-mers: {top3_kmers}",sigma=["A","C","G","U"],plot_IC=False)
    if save_pwm_to is not None:
        np.save(save_pwm_to,sequence_logo)
    
    plot_motif(motif_array=sequence_logo, ax=ax[1][1], title=f"Underlying sequence context",sigma=["A","C","G","U"],plot_IC=False)
    
    boxplot_with_stats(rl_no_motif, rl_motif, labels=("Without motif", "With motif"), 
                           ylabel="TE", title="TE based on motif occurrence", ax=ax[0][1],subsample=True)

    ax[1][0].plot(binned_positions)
    ax[1][0].set_xlabel("Decentile of sequence")
    if seq_col=="utr":
        ax[1][0].set_xlabel("5'UTR",fontsize=20)
        ax[1][0].set_xticks([0,1,2,3,4,5,6,7,8,9],["5'","","","","","","","","","-1 StartCodon"],fontsize=20)
    elif seq_col=="first_100_cds":
        ax[1][0].set_xlabel("CDS Head",fontsize=20)
        ax[1][0].set_xticks([0,1,2,3,4,5,6,7,8,9],["StartCodon","","","","","","","","","+100"],fontsize=20)
    elif seq_col=="utr3":
        ax[1][0].set_xlabel("3'UTR",fontsize=20)
        ax[1][0].set_xticks([0,1,2,3,4,5,6,7,8,9],["StopCodon","","","","","","","","","3'"],fontsize=20)
    else:
        assert False, "Invalid region!"

    ax[1][0].set_title("Position of motif across sequence body",fontsize=20)
    
    plt.tight_layout()
    if save_to is not None:
        plt.savefig(save_to+".svg", dpi=600, bbox_inches="tight")
        # plt.savefig(save_to+".png", dpi=300)
    plt.show()


def get_normalized_base_reactivities(seq,struct,norm_factors_dict = {"A":0.24400000274181366,
                                                         "C":0.05249999836087227,
                                                         "G":0.13099999725818634,
                                                         "U":0.16200000047683716,
                                                          "N":0.0}):
    result = []
    assert len(seq)==len(struct)
    for index in range(len(seq)):

        base = seq[index]
        base_react = struct[index]
        result.append(base_react-norm_factors_dict[base])
        
    return result

def _interp_nan_1d(x: np.ndarray) -> np.ndarray:
    """Linear-interpolate NaNs in a 1D array; edge NaNs are forward/backfilled."""
    x = x.astype(float)
    n = len(x)
    if n == 0:
        return x
    isnan = np.isnan(x)
    if not np.any(isnan):
        return x
    idx = np.arange(n)
    valid = ~isnan
    if np.any(valid):
        first, last = np.argmax(valid), n - 1 - np.argmax(valid[::-1])
        x[:first] = x[first]
        x[last+1:] = x[last]
    isnan = np.isnan(x)
    if np.any(~isnan):
        x[isnan] = np.interp(idx[isnan], idx[~isnan], x[~isnan])
    else:
        x[:] = 0.0
    return x

def _smooth_ma(x: np.ndarray, k: int) -> np.ndarray:
    """Simple moving average (odd k); edge-handled by padding with edge values."""
    if not k or k <= 1:
        return x
    k = int(k)
    pad = k // 2
    w = np.ones(k, dtype=float) / k
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, w, mode="valid")

def _dtw_distance_matrix(X: np.ndarray,
                         sakoe_chiba_radius: Optional[int] = None) -> np.ndarray:
    """
    Pairwise DTW distances for equal-length series with a progress bar.
    Requires dtaidistance (fast). Falls back to tslearn if available.
    """
    n = X.shape[0]
    D = np.zeros((n, n), dtype=float)
    # Try dtaidistance first
    try:
        from dtaidistance import dtw
        use_window = sakoe_chiba_radius is not None and sakoe_chiba_radius >= 0
        total = n * (n - 1) // 2
        pbar = tqdm(total=total, desc="DTW distances", unit="pair")
        for i in range(n):
            xi = X[i]
            for j in range(i + 1, n):
                if use_window:
                    d = dtw.distance_fast(xi, X[j], window=sakoe_chiba_radius)
                else:
                    d = dtw.distance_fast(xi, X[j])
                D[i, j] = D[j, i] = d
                pbar.update(1)
        pbar.close()
        return D
    except Exception:
        # Fallback: tslearn
        try:
            from tslearn.metrics import cdist_dtw
            # tslearn has no native tqdm; emulate with chunks
            # for simplicity, compute in one go (may be slower, but robust)
            with tqdm(total=1, desc="DTW distances (tslearn)", unit="step"):
                D = cdist_dtw(X, X, global_constraint="sakoe_chiba",
                              sakoe_chiba_radius=sakoe_chiba_radius)
            return D
        except Exception as e:
            raise ImportError(
                "Need either `dtaidistance` or `tslearn` installed to compute DTW distances.\n"
                f"Original error: {e}"
            )


def _smooth_ma_row(x: np.ndarray, k: int) -> np.ndarray:
    if not k or k <= 1: return x
    k = int(k)
    pad = k // 2
    w = np.ones(k, dtype=float)/k
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, w, mode="valid")

def cluster_icshape_scipy_linkage(
    signals: List[List[float]],
    meta: List[Any],
    n_clusters: int = 5,
    smooth: int = 0,
    zscore_per_window: bool = False,
    metric: str = "cosine",          # "cosine", "euclidean", "correlation", "MAE"
    linkage_method: str = "average",
) -> Dict[str, Any]:

    assert len(signals) == len(meta)
    Ls = {len(s) for s in signals}
    if len(Ls) != 1:
        raise ValueError(f"Signals must be equal-length; got lengths {sorted(Ls)}")

    X = np.asarray(signals, dtype=float)  # (n, L)

    # 0) Impute NaNs column-wise (median). If a column is all-NaN, fallback to 0.
    imp = SimpleImputer(strategy="median")
    try:
        X_imp = imp.fit_transform(X)
    except Exception:
        # fallback: per-column nanmedian with 0 for all-NaN columns
        med = np.nanmedian(X, axis=0)
        med[np.isnan(med)] = 0.0
        X_imp = np.where(np.isnan(X), med, X)

    # 1) Optional smoothing (row-wise)
    if smooth and smooth > 1:
        X_imp = np.vstack([_smooth_ma_row(r, smooth) for r in X_imp])

    # 2) Optional per-window z-score (focus on shape)
    if zscore_per_window:
        mu = X_imp.mean(axis=1, keepdims=True)
        sd = X_imp.std(axis=1, keepdims=True)
        sd_safe = np.where(sd > 1e-8, sd, 1.0)
        X_imp = (X_imp - mu) / sd_safe

    # 3) Guards for metrics that blow up on zero-variance/zero-norm rows
    if metric in ("cosine", "correlation"):
        if metric == "cosine":
            norms = np.linalg.norm(X_imp, axis=1)
            bad = norms <= 1e-12
        else:  # correlation
            variances = X_imp.var(axis=1)
            bad = variances <= 1e-12
        if np.any(bad):
            # EITHER: drop flat rows
            keep = ~bad
            if keep.sum() == 0:
                raise ValueError("All rows are constant/zero; cannot compute cosine/correlation distances.")
            dropped = np.where(bad)[0].tolist()
            # You can switch to Euclidean instead:
            # metric = "euclidean"; keep = np.ones(len(X_imp), bool)
            X_imp = X_imp[keep]
            meta = [m for i, m in enumerate(meta) if keep[i]]
            # Optionally warn: print or log the dropped indices.

    # 4) Sanity: ensure finite
    if not np.isfinite(X_imp).all():
        idx = np.argwhere(~np.isfinite(X_imp))
        raise ValueError(f"Non-finite values remain after preprocessing at positions {idx[:5]} ...")

    # 5) Condensed distance vector (fast, C-backed)
    if metric=="MAE":
        print("Using mean absolute error...")
        y = pdist(X_imp,metric="cityblock")/12
    else:
        y = pdist(X_imp, metric=metric)

    if not np.isfinite(y).all():
        # help locate the culprit pair
        bad_idx = np.where(~np.isfinite(y))[0]
        raise ValueError(f"pdist produced non-finite distances at {bad_idx[:5]} (metric={metric}). "
                         "Likely due to zero-norm/constant rows for cosine/correlation. "
                         "Try metric='euclidean' or enable zscore_per_window.")

    # 6) Linkage and flat clusters
    Z = linkage(y, method=linkage_method, optimal_ordering=False)
    labels = fcluster(Z, t=n_clusters, criterion="maxclust") - 1  # 0-based

    # 7) Order clusters by size and remap labels
    uniq, counts = np.unique(labels, return_counts=True)
    order = [lab for lab, _ in sorted(zip(uniq, counts), key=lambda t: t[1], reverse=True)]
    remap = {old: new for new, old in enumerate(order)}
    labels_sorted = np.array([remap[l] for l in labels], dtype=int)

    # 8) Build cluster lists (return the preprocessed signals)
    clusters: List[Dict] = []
    for new_lab, old_lab in enumerate(order):
        idx = np.where(labels == old_lab)[0]
        clusters.append({
            "label": int(new_lab),
            "indices": idx.tolist(),            # indices in the filtered array
            "signals": X_imp[idx].copy(),       # PREPROCESSED signals
            "meta":    [meta[i] for i in idx],
            "size":    int(len(idx)),
        })

    return {
        "labels": labels_sorted,
        "labels_original": labels,
        "clusters": clusters,
        "linkage": Z,
        "metric": metric,
        "linkage_method": linkage_method,
    }


def create_flattened_input_list_for_structure_prediction(peaks,seqs,structs,deltas):
    """
    Create list of inputs for structure prediction alog
    """
    assert len(peaks)==len(seqs)==len(structs)==len(deltas)
    result = []
    for seq_index in range(len(peaks)):
        for kmer_index in range(len(peaks[seq_index])):
            assert len(peaks[seq_index])==len(seqs[seq_index])==len(structs[seq_index])==len(deltas[seq_index])
            result.append([seqs[seq_index][kmer_index],structs[seq_index][kmer_index],
             [peaks[seq_index][kmer_index],peaks[seq_index][kmer_index],seq_index,deltas[seq_index][kmer_index]]])
    return result


def main_method(ATTRIB_MAPS,
    DATA,
    TESTED_GENES,
    SEQ_COL,
    OUTDIR,
    PEAK_WINDOW = 3,
    MAX_EDIT_DISTANCE=2,
    MIN_SCORE=0.8,
    THRESHOLD_PERCENTAGE=0.05,
    MIN_CLUSTER_SIZE=100,
    PEAK_CALLING_FN=get_valid_peaks,
    ONLY_GENES_WITH_HELPING_STRUCTURE=False,
    VERBOSE=True,
    THRESHOLD_POS=None,
    THRESHOLD_NEG=None,
    FROM=None,
    TO=None):
    
    print("Peak window: ",PEAK_WINDOW)
    
    data = load_an_merge_data_and_attrib_maps(ATTRIB_MAPS,DATA,TESTED_GENES,SEQ_COL)
    
    data["structure_attmaps"] = data["structure_attmaps"].apply(lambda x: prepare_attrib_map(x))
    
    # Only call peaks from specific part of attrib map
    if FROM is not None and TO is not None:
        data["structure_attmaps"] = data["structure_attmaps"].apply(lambda x: x[FROM:TO])
    
    
    attmaps = data["structure_attmaps"].tolist()
    
    # Remove empty maps
    data = data[data["structure_attmaps"].apply(lambda x: np.sum(x)!=0)]
    
    if ONLY_GENES_WITH_HELPING_STRUCTURE:
        print("Len before filtering: ",len(data))
        data = data[data["better_with_structure"]==True]
        print("Len after filtering: ",len(data))
    
    
    # Padding was already removed
    
    print("Starting workflow...")
    
    if OUTDIR is not None:
        if not os.path.isdir(OUTDIR):
            os.mkdir(OUTDIR)
    
    print("Calculating threshold for peak calling...")
    
    pos_peak_heights = []
    neg_peak_heights = []
    
    for sig in tqdm(data["structure_attmaps"].tolist()):
        p,n,_,_ = PEAK_CALLING_FN(sig,verbose=False,peak_window=PEAK_WINDOW)
        pos_peak_heights+=p
        neg_peak_heights+=n
    
    # Remove peaks with "wrong" sign for threshold calculation
    pos_peak_heights = [x for x in pos_peak_heights if x>=0]
    neg_peak_heights = [x for x in neg_peak_heights if x<=0]
    
    if VERBOSE:
        fig,ax = plt.subplots(1,2,figsize=(8,3))
        ax[0].hist(neg_peak_heights)
        ax[1].hist(pos_peak_heights)
        fig.suptitle("Distribution of peak heights for threshold computation")
        fig.tight_layout()
        plt.show()
    
    
    pos_threshold = top_x_percent(pos_peak_heights,percentage = THRESHOLD_PERCENTAGE) if THRESHOLD_POS is None else THRESHOLD_POS
    
    if VERBOSE:
        print("Threshold for positives: ",pos_threshold)
    
    if len(neg_peak_heights)>0:
        neg_threshold = top_x_percent([x*-1 for x in neg_peak_heights],percentage = THRESHOLD_PERCENTAGE)*-1 if THRESHOLD_NEG is None else THRESHOLD_NEG
        if VERBOSE:
            print("Threshold for negatives: ",neg_threshold)
    else:
        print("No negative peaks found!")
        neg_threshold = -100000
        
    print("Finding peaks in attribution signal...")
        
    pos_peaks = []
    neg_peaks = []
    
    pos_deltas = []
    neg_deltas = []
    
    pos_seq = []
    neg_seq = []
    
    pos_struct = []
    neg_struct = []
    
    
    
    for _,row in tqdm(data.iterrows(),total=len(data)):
    
        pos_d,neg_d,pos_indices,neg_indices = PEAK_CALLING_FN(row.structure_attmaps,pos_threshold,neg_threshold,peak_window=PEAK_WINDOW)
        pos_peaks.append(pos_indices)
        neg_peaks.append(neg_indices)
    
        pos_deltas.append(pos_d)
        neg_deltas.append([abs(x) for x in neg_d])
    
        pos_seq.append([extract_kmer_from_peak_index(x,row[SEQ_COL],row[SEQ_COL+"_struct"],peak_flank=PEAK_WINDOW)[0] for x in pos_indices])
        neg_seq.append([extract_kmer_from_peak_index(x,row[SEQ_COL],row[SEQ_COL+"_struct"],peak_flank=PEAK_WINDOW)[0] for x in neg_indices])
    
        pos_struct.append([extract_kmer_from_peak_index(x,row[SEQ_COL],row[SEQ_COL+"_struct"],peak_flank=PEAK_WINDOW)[1] for x in pos_indices])
        neg_struct.append([extract_kmer_from_peak_index(x,row[SEQ_COL],row[SEQ_COL+"_struct"],peak_flank=PEAK_WINDOW)[1] for x in neg_indices])
    
    
    if SEQ_COL=="first_100_cds" and "mouse" in TESTED_GENES:
        norm_factors_dict = {"A":0.24400000274181366,
                                 "C":0.05249999836087227,
                                 "G":0.13099999725818634,
                                 "U":0.16200000047683716,
                                  "N":0.0}
        
        norm_factors_dicts_bins=[{'A': 0.28200000524520874, 'C': 0.04699999839067459, 'G': 0.13300000131130219, 'U': 0.17299999296665192,"N":0.0},
            {'A': 0.2590000033378601, 'C': 0.054999999701976776, 'G': 0.13641666620969772, 'U': 0.1783333271741867,"N":0.0},
            {'A': 0.25099998712539673, 'C': 0.0560000017285347, 'G': 0.13600000739097595, 'U': 0.16699999570846558,"N":0.0},
            {'A': 0.24300000071525574, 'C': 0.050999999046325684, 'G': 0.1289999932050705, 'U': 0.16058333218097687,"N":0.0},
            {'A': 0.23749999701976776, 'C': 0.050999999046325684, 'G': 0.12600000202655792, 'U': 0.1550000011920929,"N":0.0},
            {'A': 0.23733332753181458, 'C': 0.05375000089406967, 'G': 0.12999999523162842, 'U': 0.16099999845027924,"N":0.0},
            {'A': 0.23849999904632568, 'C': 0.052799999713897705, 'G': 0.13099999725818634, 'U': 0.16341666132211685,"N":0.0},
            {'A': 0.22550000250339508, 'C': 0.050999999046325684, 'G': 0.12700000405311584, 'U': 0.15114285051822662,"N":0.0},
            {'A': 0.2321999967098236, 'C': 0.05299999937415123, 'G': 0.125, 'U': 0.15600000321865082,"N":0.0},
            {'A': 0.23666666448116302, 'C': 0.052000001072883606, 'G': 0.13066667318344116, 'U': 0.15800000727176666,"N":0.0}]

        print("Using mouse CDS norm factors")
        

    elif SEQ_COL=="utr3" and "mouse" in TESTED_GENES:
        norm_factors_dict = {"A":0.3152500092983246,
                             "C":0.09200000017881393,
                             "G":0.1525000035762787,
                             "U":0.23800000548362732,
                              "N":0.0}
        norm_factors_dicts_bins=[{'A': 0.2915000021457672, 'C': 0.08100000023841858, 'G': 0.1459999978542328, 'U': 0.20900000631809235,"N":0.0},
            {'A': 0.2800000011920929, 'C': 0.07649999856948853, 'G': 0.13199999928474426, 'U': 0.20499999821186066,"N":0.0},
            {'A': 0.28333333134651184, 'C': 0.07649999856948853, 'G': 0.13500000536441803, 'U': 0.20999999344348907,"N":0.0},
            {'A': 0.2919999957084656, 'C': 0.07900000363588333, 'G': 0.13866665959358215, 'U': 0.21950000524520874,"N":0.0},
            {'A': 0.30550000071525574, 'C': 0.08699999749660492, 'G': 0.14550000429153442, 'U': 0.23258333653211594,"N":0.0},
            {'A': 0.32249999046325684, 'C': 0.09399999678134918, 'G': 0.15199999511241913, 'U': 0.24300000071525574,"N":0.0},
            {'A': 0.34200000762939453, 'C': 0.10199999809265137, 'G': 0.16300000250339508, 'U': 0.26100000739097595,"N":0.0},
            {'A': 0.3580000102519989, 'C': 0.1120000034570694, 'G': 0.17399999499320984, 'U': 0.27549999952316284,"N":0.0},
            {'A': 0.3790000081062317, 'C': 0.12099999934434891, 'G': 0.18700000643730164, 'U': 0.29100000858306885,"N":0.0},
            {'A': 0.3449999988079071, 'C': 0.11599999666213989, 'G': 0.1850000023841858, 'U': 0.26899999380111694,"N":0.0}]
        
        print("Using mouse 3'UTR norm factors")

    elif SEQ_COL=="utr" and "mouse" in TESTED_GENES:
        norm_factors_dict = {"A":0.2720000147819519,
                             "C":0.05700000002980232,
                             "G":0.12681666761636734,
                             "U":0.19766665995121002,
                              "N":0.0}
        
        norm_factors_dicts_bins=[{'A': 0.3569999933242798, 'C': 0.07599999755620956, 'G': 0.14800000190734863, 'U': 0.2919999957084656,"N":0.0},
            {'A': 0.3089999854564667, 'C': 0.06499999761581421, 'G': 0.13300000131130219, 'U': 0.2409999966621399,"N":0.0},
            {'A': 0.29899999499320984, 'C': 0.05999999865889549, 'G': 0.12600000202655792, 'U': 0.22866666316986084,"N":0.0},
            {'A': 0.28600001335144043, 'C': 0.06212499924004078, 'G': 0.1262499988079071, 'U': 0.2147499993443489,"N":0.0},
            {'A': 0.28033334016799927, 'C': 0.061000000685453415, 'G': 0.12700000405311584, 'U': 0.20499999821186066,"N":0.0},
            {'A': 0.27000001072883606, 'C': 0.05700000002980232, 'G': 0.12656249850988388, 'U': 0.20200000703334808,"N":0.0},
            {'A': 0.26874999701976776, 'C': 0.0560000017285347, 'G': 0.12600000202655792, 'U': 0.19599999487400055,"N":0.0},
            {'A': 0.2634499967098236, 'C': 0.05433333292603493, 'G': 0.1262499988079071, 'U': 0.18299999833106995,"N":0.0},
            {'A': 0.2460000067949295, 'C': 0.05283333361148834, 'G': 0.12099999934434891, 'U': 0.17100000381469727,"N":0.0},
            {'A': 0.25600001215934753, 'C': 0.052000001072883606, 'G': 0.12600000202655792, 'U': 0.16500000655651093,"N":0.0}]

        print("Using mouse 5'UTR norm factors")

        
    elif SEQ_COL=="first_100_cds" and "human" in TESTED_GENES:
        norm_factors_dict = {"A":0.46700000762939453,
                             "C":0.16599999368190765,
                             "G":0.24699999392032623,
                             "U":0.33500000834465027,
                             "N":0.0}
        
        norm_factors_dicts_bins=[{'A': 0.5, 'C': 0.15399999916553497, 'G': 0.24699999392032623, 'U': 0.3709999918937683,"N":0.0},
            {'A': 0.49799999594688416, 'C': 0.17000000178813934, 'G': 0.2630000114440918, 'U': 0.35199999809265137,"N":0.0},
            {'A': 0.48500001430511475, 'C': 0.17299999296665192, 'G': 0.2540000081062317, 'U': 0.3479999899864197,"N":0.0},
            {'A': 0.4819999933242798, 'C': 0.16899999976158142, 'G': 0.25, 'U': 0.32899999618530273,"N":0.0},
            {'A': 0.45899999141693115, 'C': 0.164000004529953, 'G': 0.24300000071525574, 'U': 0.33500000834465027,"N":0.0},
            {'A': 0.4560000002384186, 'C': 0.1679999977350235, 'G': 0.25099998712539673, 'U': 0.32199999690055847,"N":0.0},
            {'A': 0.460999995470047, 'C': 0.16699999570846558, 'G': 0.24300000071525574, 'U': 0.3319999873638153,"N":0.0},
            {'A': 0.4440000057220459, 'C': 0.16200000047683716, 'G': 0.23999999463558197, 'U': 0.32199999690055847,"N":0.0},
            {'A': 0.4429999887943268, 'C': 0.16599999368190765, 'G': 0.23899999260902405, 'U': 0.3140000104904175,"N":0.0},
            {'A': 0.4480000138282776, 'C': 0.16200000047683716, 'G': 0.24199999868869781, 'U': 0.3230000138282776,"N":0.0}]

        print("Using human CDS norm factors")

            
    elif SEQ_COL=="utr3" and "human" in TESTED_GENES:
        norm_factors_dict = {"A":0.3619999885559082,
                             "C":0.1420000046491623,
                             "G":0.18000000715255737,
                             "U":0.2720000147819519,
                             "N":0.0}
    
        
        norm_factors_dicts_bins=[{'A': 0.39399999380111694, 'C': 0.14900000393390656, 'G': 0.1940000057220459, 'U': 0.28200000524520874,"N":0.0},
            {'A': 0.37299999594688416, 'C': 0.14300000667572021, 'G': 0.1809999942779541, 'U': 0.2770000100135803,"N":0.0},
            {'A': 0.37299999594688416, 'C': 0.14399999380111694, 'G': 0.1809999942779541, 'U': 0.27900001406669617,"N":0.0},
            {'A': 0.367000013589859, 'C': 0.14300000667572021, 'G': 0.17900000512599945, 'U': 0.2750000059604645,"N":0.0},
            {'A': 0.3720000088214874, 'C': 0.14399999380111694, 'G': 0.18199999630451202, 'U': 0.28299999237060547,"N":0.0},
            {'A': 0.36800000071525574, 'C': 0.14300000667572021, 'G': 0.17900000512599945, 'U': 0.27900001406669617,"N":0.0},
            {'A': 0.36899998784065247, 'C': 0.14399999380111694, 'G': 0.1809999942779541, 'U': 0.27900001406669617,"N":0.0},
            {'A': 0.36650000512599945, 'C': 0.14499999582767487, 'G': 0.18000000715255737, 'U': 0.2750000059604645,"N":0.0},
            {'A': 0.3409999907016754, 'C': 0.13899999856948853, 'G': 0.1770000010728836, 'U': 0.2630000114440918,"N":0.0},
            {'A': 0.22499999403953552, 'C': 0.10899999737739563, 'G': 0.14100000262260437, 'U': 0.19599999487400055,"N":0.0}]

        print("Using human 3'UTR norm factors")

    elif SEQ_COL=="utr" and "human" in TESTED_GENES:
        norm_factors_dict = {"A":0.47999998927116394,
                             "C":0.16699999570846558,
                             "G":0.22200000286102295,
                             "U":0.3529999852180481,
                              "N":0.0}
        
        norm_factors_dicts_bins=[{'A': 0.503000020980835, 'C': 0.2029999941587448, 'G': 0.22100000083446503, 'U': 0.41600000858306885,"N":0.0},
            {'A': 0.5109999775886536, 'C': 0.18199999630451202, 'G': 0.21699999272823334, 'U': 0.38750000298023224,"N":0.0},
            {'A': 0.5139999985694885, 'C': 0.17800000309944153, 'G': 0.2290000021457672, 'U': 0.38999998569488525,"N":0.0},
            {'A': 0.49000000953674316, 'C': 0.17000000178813934, 'G': 0.22499999403953552, 'U': 0.36800000071525574,"N":0.0},
            {'A': 0.4950000047683716, 'C': 0.16699999570846558, 'G': 0.22599999606609344, 'U': 0.3540000021457672,"N":0.0},
            {'A': 0.4830000102519989, 'C': 0.16500000655651093, 'G': 0.21899999678134918, 'U': 0.3580000102519989,"N":0.0},
            {'A': 0.4909999966621399, 'C': 0.16599999368190765, 'G': 0.23000000417232513, 'U': 0.35199999809265137,"N":0.0},
            {'A': 0.4729999899864197, 'C': 0.1589999943971634, 'G': 0.2150000035762787, 'U': 0.3319999873638153,"N":0.0},
            {'A': 0.453000009059906, 'C': 0.15199999511241913, 'G': 0.2150000035762787, 'U': 0.32499998807907104,"N":0.0},
            {'A': 0.4480000138282776, 'C': 0.15800000727176666, 'G': 0.21899999678134918, 'U': 0.3070000112056732,"N":0.0}]
         
        print("Using human 5'UTR norm factors")
        
        
        
    pos_struct_norm = []
    neg_struct_norm = []
    
    
    for x,y in zip(flatten_list(pos_seq),flatten_list(pos_struct)):
        pos_struct_norm.append(get_normalized_base_reactivities(x,y,norm_factors_dict=norm_factors_dict))
    
    for x,y in zip(flatten_list(neg_seq),flatten_list(neg_struct)):
        neg_struct_norm.append(get_normalized_base_reactivities(x,y,norm_factors_dict=norm_factors_dict))
    
    
    pos_inputs = create_flattened_input_list_for_structure_prediction(pos_peaks,pos_seq,pos_struct,pos_deltas)
    neg_inputs = create_flattened_input_list_for_structure_prediction(neg_peaks,neg_seq,neg_struct,neg_deltas)
    
    
    assert len(data)==len(pos_peaks)
    assert len(data)==len(neg_peaks)
    assert len(data)==len(pos_deltas)
    assert len(data)==len(neg_deltas)
    
    assert len(data)==len(pos_struct)
    assert len(data)==len(neg_seq)
    
    
    pos_kmer_count=len(flatten_list(pos_peaks))
    neg_kmer_count=len(flatten_list(neg_peaks))

    if VERBOSE:
    
        print("Amount of extracted positive kmers: ",pos_kmer_count)
        print("Amount of extracted negative kmers: ",neg_kmer_count)      

        print("Positive structure peak logo: ")
        plot_sequence_logo(flatten_list(pos_seq))
        plot_structure_signal([padding2nan(x[1]) for x in pos_inputs])
        plot_structure_signal([padding2nan(x) for x in pos_struct_norm])
        print("Most common pos sequences: ",Counter(flatten_list(pos_seq)).most_common()[:5])

        print("Negative structure peak logo: ")
        plot_sequence_logo(flatten_list(neg_seq))
        plot_structure_signal([padding2nan(x[1]) for x in neg_inputs])
        plot_structure_signal([padding2nan(x) for x in neg_struct_norm])
        print("Most common neg sequences: ",Counter(flatten_list(neg_seq)).most_common()[:5])

    pos_seq_kmers = flatten_list(pos_seq)
    neg_seq_kmers = flatten_list(neg_seq)
    
    pos_struct_meta = flatten_peak_list(pos_peaks)
    neg_struct_meta = flatten_peak_list(neg_peaks)
    
    pos_struct_kmers = [padding2nan(x[1]) for x in pos_inputs]
    neg_struct_kmers = [padding2nan(x[1]) for x in neg_inputs]
    
    if VERBOSE:
    
        print("Positive peaks with low reactivity: ")
        cluster_low_reactivity_peaks(pos_struct_kmers,pos_struct_meta,data,
                                     SEQ_COL,norm_factors_dict,norm_factors_dicts_bins,PEAK_WINDOW,save_pwm_to="pos_low_react.npy")

        print("Negative peaks with low reactivity: ")
        cluster_low_reactivity_peaks(neg_struct_kmers,neg_struct_meta,data,
                                     SEQ_COL,norm_factors_dict,norm_factors_dicts_bins,PEAK_WINDOW,save_pwm_to="neg_low_react.npy")

        print("Positive peaks with high reactivity: ")
        cluster_high_reactivity_peaks(pos_struct_kmers,pos_struct_meta,data,
                                     SEQ_COL,norm_factors_dict,norm_factors_dicts_bins,PEAK_WINDOW,save_pwm_to="pos_high_react.npy")

        print("Negative peaks with high reactivity: ")
        cluster_high_reactivity_peaks(neg_struct_kmers,neg_struct_meta,data,
                                     SEQ_COL,norm_factors_dict,norm_factors_dicts_bins,PEAK_WINDOW,save_pwm_to="neg_high_react.npy")

    
    res = cluster_icshape_scipy_linkage(
        pos_struct_kmers, pos_struct_meta
    )
    
    print("...............................................................................................................")
    print(".......................................Positive clusters: .....................................................")
    print("...............................................................................................................")
    
        
    
    for index in range(len(res["clusters"])):
        analyze_and_visualize_shape_motif(res["clusters"][index]["signals"],res["clusters"][index]["meta"],data,SEQ_COL,norm_factors_dict,norm_factors_dicts_bins,
                                          peak_window=PEAK_WINDOW,save_to=f"{OUTDIR}/pos_motif_{index}" if OUTDIR is not None else None,min_support=MIN_CLUSTER_SIZE)
    
    res = cluster_icshape_scipy_linkage(
        neg_struct_kmers, neg_struct_meta
    )
    
    print("...............................................................................................................")
    print(".......................................Negative clusters: .....................................................")
    print("...............................................................................................................")
    
    for index in range(len(res["clusters"])):
        analyze_and_visualize_shape_motif(res["clusters"][index]["signals"],res["clusters"][index]["meta"],data,SEQ_COL,norm_factors_dict,norm_factors_dicts_bins,
                                          peak_window=PEAK_WINDOW,save_to=f"{OUTDIR}/neg_motif_{index}" if OUTDIR is not None else None,min_support=MIN_CLUSTER_SIZE)




