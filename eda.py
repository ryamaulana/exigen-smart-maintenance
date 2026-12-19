import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# Load Data
df_komplain = pd.read_excel('data/aset_komplain_enriched.xlsx')
df_master = pd.read_excel('data/master_aset_enriched.xlsx')
df_ganti = pd.read_excel('data/riwayat_penggantian_aset.xlsx')

# Parsing dates
df_komplain['Tanggal Pengerjaan'] = pd.to_datetime(df_komplain['Tanggal Pengerjaan'], format='%d-%m-%Y', errors='coerce')
df_master['Tanggal Instalasi'] = pd.to_datetime(df_master['Tanggal Instalasi'], format='%d-%m-%Y', errors='coerce')
df_ganti['Tanggal Penggantian'] = pd.to_datetime(df_ganti['Tanggal Penggantian'], format='%d-%m-%Y', errors='coerce')

df_komplain = df_komplain.rename(columns={'ID Aset': 'ID'})
df_master = df_master.rename(columns={'ID': 'ID'})

def process_and_export(df_g_source, output_path, filter_umur_nol=True):
    df_g = df_g_source.copy()
    df_g = df_g.rename(columns={'ID Aset Lama': 'ID'})
    
    # Merge master
    df_exp = pd.merge(df_g[['ID', 'Nama Aset Lama', 'Tanggal Penggantian', 'Alasan Penggantian']], 
                         df_master[['ID', 'Kategori', 'Tipe', 'Tanggal Instalasi']], 
                         on='ID', how='inner')
    
    # Hitung Umur
    df_exp['Umur_Hari'] = (df_exp['Tanggal Penggantian'] - df_exp['Tanggal Instalasi']).dt.days
    
    if filter_umur_nol:
        df_exp = df_exp[df_exp['Umur_Hari'] > 0]
        
    # Pisahkan komplain valid (sebelum ganti) dan hantu (setelah ganti)
    # Include 'Biaya Perbaikan' column for dynamic cost analysis
    df_k_merged = pd.merge(df_komplain[['ID', 'Tanggal Pengerjaan', 'Biaya Perbaikan']], df_exp[['ID', 'Tanggal Penggantian']], on='ID', how='inner')
    
    # Komplain Valid
    df_k_valid = df_k_merged[df_k_merged['Tanggal Pengerjaan'] <= df_k_merged['Tanggal Penggantian']]
    
    # Aggregate valid complaints metrics per asset
    valid_stats = df_k_valid.groupby('ID').agg(
        Tanggal_Komplain_Terakhir=('Tanggal Pengerjaan', 'max'),
        Total_Komplain=('Tanggal Pengerjaan', 'count'),
        Total_Biaya_Perbaikan=('Biaya Perbaikan', 'sum')
    ).reset_index()
    
    # Komplain Hantu
    df_k_hantu = df_k_merged[df_k_merged['Tanggal Pengerjaan'] > df_k_merged['Tanggal Penggantian']]
    last_hantu = df_k_hantu.groupby('ID')['Tanggal Pengerjaan'].max().reset_index()
    last_hantu = last_hantu.rename(columns={'Tanggal Pengerjaan': 'Tanggal_Komplain_Hantu'})
    
    # Merge back to export
    df_exp = pd.merge(df_exp, valid_stats, on='ID', how='left')
    df_exp = pd.merge(df_exp, last_hantu, on='ID', how='left')
    
    df_exp['Total_Komplain'] = df_exp['Total_Komplain'].fillna(0)
    df_exp['Total_Biaya_Perbaikan'] = df_exp['Total_Biaya_Perbaikan'].fillna(0)
    
    # Calculate Jeda
    df_exp['Jeda_Komplain_Ke_Ganti (Hari)'] = (df_exp['Tanggal Penggantian'] - df_exp['Tanggal_Komplain_Terakhir']).dt.days
    
    # Status
    df_exp['Status_Kematian'] = np.where(df_exp['Tanggal_Komplain_Terakhir'].isna(), 'Mati Mendadak (Tanpa Komplain)', 'Mati Setelah Komplain')
    df_exp['Ada_Komplain_Hantu'] = np.where(df_exp['Tanggal_Komplain_Hantu'].notna(), 'Ya', 'Tidak')
    
    # Format Dates to string for Excel readability (make a copy to prevent slicing warnings or affecting returned df)
    df_exp_excel = df_exp.copy()
    date_cols = ['Tanggal Penggantian', 'Tanggal Instalasi', 'Tanggal_Komplain_Terakhir', 'Tanggal_Komplain_Hantu']
    for col in date_cols:
        df_exp_excel[col] = df_exp_excel[col].dt.strftime('%d-%m-%Y')
        
    # Rearrange columns
    cols = ['ID', 'Nama Aset Lama', 'Kategori', 'Tipe', 'Tanggal Instalasi', 'Tanggal Penggantian', 'Umur_Hari', 
            'Alasan Penggantian', 'Status_Kematian', 'Total_Komplain', 'Total_Biaya_Perbaikan', 'Tanggal_Komplain_Terakhir', 
            'Jeda_Komplain_Ke_Ganti (Hari)', 'Ada_Komplain_Hantu', 'Tanggal_Komplain_Hantu']
    df_exp_excel = df_exp_excel[cols]
    
    # Save to Excel
    df_exp_excel.to_excel(output_path, index=False)
    print(f"Data berhasil diekspor ke: {output_path}")
    return df_exp

# ==========================================
# VISUALIZATION FUNCTIONS (PREMIUM DESIGNS)
# ==========================================

def generate_plots(df_raw, df_valid, df_komplain, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # Configure Matplotlib styling for premium look
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
    plt.rcParams['axes.edgecolor'] = '#cccccc'
    plt.rcParams['axes.linewidth'] = 0.8
    
    # 1. Target Distribution
    plot_target_distribution(df_valid, output_dir)
    
    # 2. Severity Distribution
    plot_severity_distribution(df_komplain, output_dir)
    
    # 3. Repair Cost Distribution (Log scale)
    plot_repair_cost_distribution(df_komplain, output_dir)
    
    # 4. Correlation Heatmap
    plot_correlation_heatmap(df_valid, output_dir)
    
    # 5. Boxplot per Category
    plot_boxplot_per_kategori(df_valid, output_dir)
    
    # 6. IQR Outlier Filtering Justification
    plot_outlier_filtering_justification(df_raw, df_valid, output_dir)

def plot_target_distribution(df_valid, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    umur = df_valid['Umur_Hari'].dropna()
    
    # Histogram
    n, bins, patches = ax.hist(umur, bins=30, density=True, color='#2b5c8f', alpha=0.7, edgecolor='white', label='Frekuensi Histogram')
    
    # KDE smooth line
    kde = gaussian_kde(umur)
    x_range = np.linspace(umur.min(), umur.max(), 300)
    ax.plot(x_range, kde(x_range), color='#e05a47', linewidth=2.5, label='KDE (Kepadatan Densitas)')
    
    # Formatting
    ax.set_title('Distribusi Target: Umur Aset Sebelum Kerusakan Alami (Umur_Hari)', fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Umur Hari', fontsize=10, labelpad=8)
    ax.set_ylabel('Kepadatan (Density)', fontsize=10, labelpad=8)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Stats annotation
    stats_text = (f"Mean: {umur.mean():.1f} hari\n"
                  f"Median: {umur.median():.1f} hari\n"
                  f"Std Dev: {umur.std():.1f} hari\n"
                  f"Jumlah Aset: {len(umur)}")
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=9.5,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', edgecolor='#cccccc', alpha=0.9))
    
    ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='none')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_target_distribution.png'), dpi=150)
    plt.close()

def plot_severity_distribution(df_komplain, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    
    counts = df_komplain['Severity'].value_counts()
    categories = ['Fatal', 'Berat', 'Sedang', 'Ringan']
    categories = [cat for cat in categories if cat in counts.index]
    values = [counts[cat] for cat in categories]
    
    colors = ['#b30000', '#e65c00', '#ffb300', '#2db300'] # Fatal, Berat, Sedang, Ringan
    
    bars = ax.bar(categories, values, color=colors[:len(categories)], width=0.55, alpha=0.85)
    
    # Add count labels on top of bars
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + (max(values)*0.015), f"{yval:,}", ha='center', va='bottom', fontsize=9.5, fontweight='bold')
        
    ax.set_title('Distribusi Tingkat Keparahan (Severity) Komplain', fontsize=12, fontweight='bold', pad=15)
    ax.set_ylabel('Jumlah Komplain', fontsize=10, labelpad=8)
    ax.set_xlabel('Severity', fontsize=10, labelpad=8)
    ax.grid(True, axis='y', linestyle='--', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '02_severity_distribution.png'), dpi=150)
    plt.close()

def plot_repair_cost_distribution(df_komplain, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    biaya = df_komplain['Biaya Perbaikan'].dropna()
    
    log_biaya = np.log10(biaya)
    n, bins, patches = ax.hist(log_biaya, bins=30, color='#6f42c1', alpha=0.75, edgecolor='white')
    
    # X-axis ticks
    tick_values = [50000, 100000, 500000, 1000000, 5000000, 10000000, 50000000]
    tick_labels = ['50k', '100k', '500k', '1M', '5M', '10M', '50M']
    
    ax.set_xticks(np.log10(tick_values))
    ax.set_xticklabels(tick_labels)
    
    ax.set_title('Distribusi Biaya Perbaikan (Skala Log-10)', fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Biaya Perbaikan (Rupiah)', fontsize=10, labelpad=8)
    ax.set_ylabel('Frekuensi Komplain', fontsize=10, labelpad=8)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    stats_text = (f"Mean: Rp {biaya.mean():,.0f}\n"
                  f"Median: Rp {biaya.median():,.0f}\n"
                  f"Min: Rp {biaya.min():,.0f}\n"
                  f"Max: Rp {biaya.max():,.0f}")
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=9.5,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', edgecolor='#cccccc', alpha=0.9))
            
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '03_repair_cost_distribution.png'), dpi=150)
    plt.close()

def plot_correlation_heatmap(df_valid, output_dir):
    features = ['Total_Komplain', 'Total_Biaya_Perbaikan', 'Umur_Hari']
    corr_matrix = df_valid[features].corr()
    
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
    
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.75)
    cbar.ax.set_ylabel('Korelasi Pearson', rotation=-90, va="bottom", fontsize=10)
    
    ax.set_xticks(np.arange(len(features)))
    ax.set_yticks(np.arange(len(features)))
    ax.set_xticklabels(['Total Komplain', 'Total Biaya', 'Umur Hari'], fontsize=10)
    ax.set_yticklabels(['Total Komplain', 'Total Biaya', 'Umur Hari'], fontsize=10)
    
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    
    for i in range(len(features)):
        for j in range(len(features)):
            val = corr_matrix.iloc[i, j]
            color = 'black' if abs(val) < 0.5 else 'white'
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontweight='bold', fontsize=11)
            
    ax.set_title('Matriks Korelasi Fitur Dinamis', fontsize=12, fontweight='bold', pad=18)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '04_correlation_heatmap.png'), dpi=150)
    plt.close()

def plot_boxplot_per_kategori(df_valid, output_dir):
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    
    medians = df_valid.groupby('Kategori')['Umur_Hari'].median().sort_values()
    categories = medians.index.tolist()
    
    data = [df_valid[df_valid['Kategori'] == cat]['Umur_Hari'].dropna().values for cat in categories]
    
    box = ax.boxplot(data, vert=True, patch_artist=True, labels=categories, widths=0.45)
    
    # Premium colors
    colors = ['#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78', '#2ca02c', '#98df8a', '#d62728', '#ff9896', '#9467bd', '#c5b0d5']
    while len(colors) < len(categories):
        colors.extend(colors)
        
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
        patch.set_edgecolor('#444444')
        
    for median in box['medians']:
        median.set_color('#b30000')
        median.set_linewidth(2)
        
    ax.set_title('Heterogenitas Umur_Hari per Kategori Aset', fontsize=12, fontweight='bold', pad=15)
    ax.set_ylabel('Umur Hari', fontsize=10, labelpad=8)
    ax.set_xlabel('Kategori Aset', fontsize=10, labelpad=8)
    ax.grid(True, axis='y', linestyle='--', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '05_umur_hari_boxplot.png'), dpi=150)
    plt.close()

def plot_outlier_filtering_justification(df_raw, df_valid, output_dir):
    umur = df_valid['Umur_Hari'].dropna()
    q1 = umur.quantile(0.25)
    q3 = umur.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    df_no_outliers = df_valid[(df_valid['Umur_Hari'] >= lower_bound) & (df_valid['Umur_Hari'] <= upper_bound)]
    num_outliers_removed = len(df_valid) - len(df_no_outliers)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Before filtering (Raw replacement ages)
    raw_umur = df_raw['Umur_Hari'].dropna()
    ax1.hist(raw_umur, bins=30, color='#e05a47', alpha=0.7, edgecolor='white')
    ax1.axvline(0, color='black', linestyle='--', linewidth=1.5, label='Batas Umur Valid (0 Hari)')
    ax1.set_title('1. Sebelum Filter (Semua Riwayat Penggantian)', fontsize=11, fontweight='semibold')
    ax1.set_xlabel('Umur Hari', fontsize=10)
    ax1.set_ylabel('Frekuensi', fontsize=10)
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Plot 2: After domain filtering & IQR Outlier bounds
    ax2.hist(umur, bins=30, color='#2b5c8f', alpha=0.7, edgecolor='white', label='Data Alami Valid')
    ax2.axvline(lower_bound, color='#b30000', linestyle=':', linewidth=2, label=f'Batas Bawah IQR ({lower_bound:.1f})')
    ax2.axvline(upper_bound, color='#b30000', linestyle=':', linewidth=2, label=f'Batas Atas IQR ({upper_bound:.1f})')
    ax2.set_title('2. Setelah Filter Alami (Dengan Batas IQR)', fontsize=11, fontweight='semibold')
    ax2.set_xlabel('Umur Hari', fontsize=10)
    ax2.set_ylabel('Frekuensi', fontsize=10)
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    summary_text = (
        f"Justifikasi Data Cleaning & Outlier IQR:\n"
        f"- Total Riwayat Penggantian Raw: {len(df_raw)} aset\n"
        f"- Dibuang oleh Filter Administrasi (Upgrade/Spare/Kontrak): {len(df_raw) - len(df_valid)} aset\n"
        f"- Dibuang karena Umur <= 0 (Data Entry Error): {len(df_raw[df_raw['Umur_Hari'] <= 0])} aset\n"
        f"- Dibuang oleh IQR Outlier Filter: {num_outliers_removed} aset\n"
        f"  * Q1 = {q1:.1f}, Q3 = {q3:.1f}, IQR = {iqr:.1f}\n"
        f"  * Batas IQR: [{lower_bound:.1f}, {upper_bound:.1f}] hari\n"
        f"- Dataset Final untuk Modeling: {len(df_no_outliers)} aset"
    )
    
    fig.suptitle('Justifikasi Pembersihan Data & Filter Outlier IQR', fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    
    plt.savefig(os.path.join(output_dir, '06_iqr_justification.png'), dpi=150)
    plt.close()
    
    print("\n" + "="*60)
    print(summary_text)
    print("="*60 + "\n")

# ==========================================
# MAIN EXECUTION
# ==========================================

# 1. EXPORT FILTERED (Hanya riwayat kerusakan alami)
pattern = '|'.join(['upgrade', 'standar', 'kontrak', 'spare'])
mask_valid = ~df_ganti['Alasan Penggantian'].str.contains(pattern, case=False, na=False)
df_ganti_valid = df_ganti[mask_valid].copy()

print("Memproses data riwayat penggantian alami (Filtered)...")
df_valid_processed = process_and_export(df_ganti_valid, 'data/investigasi_penggantian_aset.xlsx', filter_umur_nol=True)

# 2. EXPORT UNFILTERED (Semua data riwayat penggantian tanpa filter)
print("Memproses data semua riwayat penggantian (Unfiltered)...")
df_unfiltered_processed = process_and_export(df_ganti, 'data/investigasi_penggantian_aset_unfiltered.xlsx', filter_umur_nol=False)

# 3. GENERATE VISUALIZATIONS
print("Menghasilkan visualisasi EDA premium...")
generate_plots(df_unfiltered_processed, df_valid_processed, df_komplain, 'plots')
print("Visualisasi berhasil disimpan di direktori 'plots/'!")
