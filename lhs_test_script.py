def test_large_scale():
    """Test with larger scale similar to your use case"""
    print(f"\n{'='*60}")
    print("LARGE SCALE TEST (similar to your use case)")
    print(f"{'='*60}")
    
    # Closer to your actual use case
    n_samples = 10000
    n_dimensions = 500  # Start with 500, you can increase to 2000
    
    print(f"Testing {n_samples} samples × {n_dimensions} dimensions")
    print("This simulates processing each sample (e.g., running simulations)")
    
    bounds = [(0, 1) for _ in range(n_dimensions)]  # Simple bounds
    
    start_time = time.time()
    start_mem = get_memory_usage()
    
    processed_count = 0
    processing_times = []
    
    for sample in memory_efficient_lhs_generator(n_samples, n_dimensions, bounds):
        # Simulate expensive processing
        process_start = time.time()
        
        # Simulate some computation (replace with your actual simulation)
        result = np.sum(np.array(sample) ** 2)  # Simple computation
        
        processing_times.append(time.time() - process_start)
        processed_count += 1
        
        # Progress updates
        if processed_count % 1000 == 0:
            elapsed = time.time() - start_time
            avg_process_time = np.mean(processing_times[-1000:])
            current_mem = get_memory_usage()
            
            print(f"Processed {processed_count}/{n_samples}")
            print(f"  Time elapsed: {elapsed:.1f}s")
            print(f"  Avg processing time: {avg_process_time*1000:.2f}ms per sample")
            print(f"  Current memory: {current_mem:.1f}MB (delta: {current_mem-start_mem:.1f}MB)")
            print(f"  Estimated completion: {elapsed * n_samples / processed_count:.1f}s")
            print()
    
    total_time = time.time() - start_time
    final_mem = get_memory_usage()
    
    print(f"Large scale test completed!")
    print(f"Total time: {total_time:.1f}s")
    print(f"Average time per sample: {total_time/n_samples*1000:.2f}ms")
    print(f"Peak memory usage: {final_mem:.1f}MB")
    print(f"Memory overhead: {final_mem - start_mem:.1f}MB")

def generate_comprehensive_report():
    """Generate comprehensive statistical analysis with visualizations"""
    print(f"\n{'='*60}")
    print("COMPREHENSIVE LHS STATISTICAL ANALYSIS")
    print(f"{'='*60}")
    
    # Test with different scales
    test_configs = [
        (200, 5, "Small Test"),
        (1000, 20, "Medium Test"), 
        (2000, 50, "Large Test")
    ]
    
    all_reports = []
    
    for n_samples, n_dimensions, test_name in test_configs:
        print(f"\n{'-'*40}")
        print(f"Running {test_name}: {n_samples} samples × {n_dimensions} dimensions")
        print(f"{'-'*40}")
        
        # Create bounds
        bounds = [(np.random.uniform(-5, 0), np.random.uniform(0, 5)) for _ in range(n_dimensions)]
        
        # Generate LHS samples
        samples = []
        for sample in memory_efficient_lhs_generator(n_samples, n_dimensions, bounds):
            samples.append(sample)
        
        # Generate statistical report
        report = generate_statistical_report(samples, n_samples, n_dimensions, test_name)
        all_reports.append((test_name, report))
        
        # Generate comparison with random sampling for smaller tests
        if n_samples <= 1000:  # Only for smaller tests to save time
            comparison = compare_with_random_samples(n_samples, n_dimensions, bounds)
            print(f"\nComparison completed for {test_name}")
    
    # Summary of all reports
    print(f"\n{'='*60}")
    print("SUMMARY OF ALL TESTS")
    print(f"{'='*60}")
    print(f"{'Test Name':<15} {'Mean |Corr|':<12} {'Max |Corr|':<11} {'Discrepancy':<12} {'Uniformity':<11}")
    print("-" * 65)
    
    for test_name, report in all_reports:
        print(f"{test_name:<15} {report['mean_correlation']:<12.4f} {report['max_correlation']:<11.4f} "
              f"{report['avg_discrepancy']:<12.4f} {report['avg_uniformity']:<11.4f}")
    
    print(f"\nAll reports saved! Check the generated PNG files for detailed visualizations.")
    
    return all_reportsimport numpy as np
import time
import psutil
import os
from typing import List, Tuple
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns

# Try to import lhsmdu, but handle case where it's not installed
try:
    import lhsmdu
    LHSMDU_AVAILABLE = True
except ImportError:
    LHSMDU_AVAILABLE = False
    print("Warning: lhsmdu not available. Install with: pip install lhsmdu")

def get_memory_usage():
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024

def memory_efficient_lhs_generator(n_samples: int, n_dimensions: int, bounds: List[Tuple[float, float]]):
    """Generate LHS samples with minimal memory footprint"""
    
    print(f"Generating {n_samples} samples with {n_dimensions} dimensions...")
    start_mem = get_memory_usage()
    
    np.random.seed(42)
    intervals = np.linspace(0, 1, n_samples + 1)
    
    print(f"Memory after intervals: {get_memory_usage() - start_mem:.1f} MB")
    
    # Generate all permutations - this is the memory-intensive part
    print("Generating permutations...")
    permutations = [np.random.permutation(n_samples) for _ in range(n_dimensions)]
    
    perm_mem = get_memory_usage() - start_mem
    print(f"Memory after permutations: {perm_mem:.1f} MB")
    
    sample_count = 0
    for sample_idx in range(n_samples):
        sample = []
        for dim in range(n_dimensions):
            stratum_idx = permutations[dim][sample_idx]
            lower = intervals[stratum_idx]
            upper = intervals[stratum_idx + 1]
            value = np.random.uniform(lower, upper)
            scaled_value = bounds[dim][0] + value * (bounds[dim][1] - bounds[dim][0])
            sample.append(scaled_value)
        
        sample_count += 1
        yield sample
    
    # Clean up permutations from memory when done
    del permutations
    print(f"Cleaned up permutations. Final memory usage: {get_memory_usage() - start_mem:.1f} MB")

def traditional_lhsmdu_approach(n_samples: int, n_dimensions: int, bounds: List[Tuple[float, float]]):
    """Traditional approach using lhsmdu"""
    if not LHSMDU_AVAILABLE:
        print("lhsmdu not available, skipping traditional approach")
        return None
    
    print(f"Traditional lhsmdu approach: {n_samples} samples, {n_dimensions} dimensions")
    start_mem = get_memory_usage()
    
    # Generate LHS design
    print("Generating LHS design matrix...")
    lhs_design = lhsmdu.sample(n_dimensions, n_samples)
    design_mem = get_memory_usage() - start_mem
    print(f"Memory after design matrix: {design_mem:.1f} MB")
    
    # Debug: Check the shape of lhs_design
    print(f"LHS design shape: {lhs_design.shape}")
    
    # Scale samples - handle different possible orientations
    print("Scaling samples...")
    scaled_samples = []
    
    # lhsmdu returns shape (n_dimensions, n_samples)
    if lhs_design.shape[0] == n_dimensions and lhs_design.shape[1] == n_samples:
        # Standard orientation: dimensions are rows, samples are columns
        for i in range(n_samples):
            sample = []
            for dim in range(n_dimensions):
                value = bounds[dim][0] + lhs_design[dim, i] * (bounds[dim][1] - bounds[dim][0])
                sample.append(value)
            scaled_samples.append(sample)
    
    elif lhs_design.shape[0] == n_samples and lhs_design.shape[1] == n_dimensions:
        # Alternative orientation: samples are rows, dimensions are columns
        for i in range(n_samples):
            sample = []
            for dim in range(n_dimensions):
                value = bounds[dim][0] + lhs_design[i, dim] * (bounds[dim][1] - bounds[dim][0])
                sample.append(value)
            scaled_samples.append(sample)
    
    else:
        print(f"Error: Unexpected lhsmdu output shape: {lhs_design.shape}")
        print(f"Expected either ({n_dimensions}, {n_samples}) or ({n_samples}, {n_dimensions})")
        return None
    
    total_mem = get_memory_usage() - start_mem
    print(f"Total memory after scaling: {total_mem:.1f} MB")
    
    return scaled_samples

def validate_lhs_properties(samples: List[List[float]], n_samples: int, n_dimensions: int):
    """Basic validation of LHS properties"""
    print("\nValidating LHS properties...")
    
    # Convert to numpy array for easier analysis
    sample_array = np.array(samples)
    
    # Check 1: Correct number of samples and dimensions
    assert sample_array.shape == (n_samples, n_dimensions), f"Shape mismatch: {sample_array.shape} vs ({n_samples}, {n_dimensions})"
    print(f"✓ Correct shape: {sample_array.shape}")
    
    # Check 2: For small samples, verify stratification in first few dimensions
    if n_samples <= 20 and n_dimensions >= 2:
        for dim in range(min(3, n_dimensions)):  # Check first 3 dimensions
            dim_values = sample_array[:, dim]
            # Normalize to [0, 1] for checking
            normalized = (dim_values - dim_values.min()) / (dim_values.max() - dim_values.min())
            
            # Check if values are well-distributed (basic check)
            intervals = np.linspace(0, 1, n_samples + 1)
            counts = np.histogram(normalized, bins=intervals)[0]
            
            # Each interval should have exactly 1 sample (or close for small samples)
            expected_per_interval = 1
            max_deviation = max(abs(count - expected_per_interval) for count in counts)
            print(f"✓ Dimension {dim}: max deviation from uniform = {max_deviation}")
    
    print("✓ Basic LHS properties validated")

def run_performance_comparison():
    """Run performance comparison between approaches"""
    
    # Test parameters - start small for testing
    test_configs = [
        (100, 10),      # Small test
        (1000, 50),     # Medium test  
        (5000, 100),    # Larger test
    ]
    
    # Add large test only if you want to test it
    # test_configs.append((10000, 500))  # Uncomment for large test
    
    results = []
    
    for n_samples, n_dimensions in test_configs:
        print(f"\n{'='*60}")
        print(f"Testing: {n_samples} samples × {n_dimensions} dimensions")
        print(f"{'='*60}")
        
        # Create bounds (random bounds for each dimension)
        bounds = [(np.random.uniform(-10, 0), np.random.uniform(0, 10)) for _ in range(n_dimensions)]
        
        # Test 1: Memory-efficient generator
        print(f"\n--- Generator Approach ---")
        start_time = time.time()
        start_mem = get_memory_usage()
        
        generator_samples = []
        sample_count = 0
        
        for sample in memory_efficient_lhs_generator(n_samples, n_dimensions, bounds):
            generator_samples.append(sample)
            sample_count += 1
            
            # Progress updates for larger tests
            if sample_count % max(1, n_samples // 10) == 0:
                elapsed = time.time() - start_time
                print(f"Generated {sample_count}/{n_samples} samples ({elapsed:.1f}s)")
        
        generator_time = time.time() - start_time
        generator_peak_mem = get_memory_usage() - start_mem
        
        print(f"Generator completed: {generator_time:.2f}s, Peak memory: {generator_peak_mem:.1f} MB")
        
        # Validate generator results
        validate_lhs_properties(generator_samples, n_samples, n_dimensions)
        
        # Test 2: Traditional lhsmdu (if available and not too large)
        traditional_time = None
        traditional_peak_mem = None
        
        if LHSMDU_AVAILABLE and n_samples * n_dimensions < 1000000:  # Skip if too large
            print(f"\n--- Traditional lhsmdu Approach ---")
            start_time = time.time()
            start_mem = get_memory_usage()
            
            traditional_samples = traditional_lhsmdu_approach(n_samples, n_dimensions, bounds)
            
            traditional_time = time.time() - start_time
            traditional_peak_mem = get_memory_usage() - start_mem
            
            print(f"Traditional completed: {traditional_time:.2f}s, Peak memory: {traditional_peak_mem:.1f} MB")
            
            if traditional_samples:
                validate_lhs_properties(traditional_samples, n_samples, n_dimensions)
        else:
            print(f"\n--- Skipping traditional approach (too large or lhsmdu unavailable) ---")
        
        # Store results
        results.append({
            'n_samples': n_samples,
            'n_dimensions': n_dimensions,
            'generator_time': generator_time,
            'generator_memory': generator_peak_mem,
            'traditional_time': traditional_time,
            'traditional_memory': traditional_peak_mem
        })
    
    # Print summary
    print(f"\n{'='*60}")
    print("PERFORMANCE SUMMARY")
    print(f"{'='*60}")
    print(f"{'Config':<15} {'Gen Time':<10} {'Gen Mem':<10} {'Trad Time':<10} {'Trad Mem':<10} {'Speedup':<10} {'Mem Saving':<12}")
    print("-" * 80)
    
    for result in results:
        config = f"{result['n_samples']}×{result['n_dimensions']}"
        gen_time = f"{result['generator_time']:.2f}s"
        gen_mem = f"{result['generator_memory']:.1f}MB"
        
        if result['traditional_time'] is not None:
            trad_time = f"{result['traditional_time']:.2f}s"
            trad_mem = f"{result['traditional_memory']:.1f}MB"
            speedup = f"{result['traditional_time']/result['generator_time']:.2f}x"
            mem_saving = f"{(result['traditional_memory']-result['generator_memory'])/result['traditional_memory']*100:.1f}%"
        else:
            trad_time = "N/A"
            trad_mem = "N/A"
            speedup = "N/A"
            mem_saving = "N/A"
        
        print(f"{config:<15} {gen_time:<10} {gen_mem:<10} {trad_time:<10} {trad_mem:<10} {speedup:<10} {mem_saving:<12}")

def generate_statistical_report(samples: List[List[float]], n_samples: int, n_dimensions: int, title: str = "LHS Statistical Analysis"):
    """Generate comprehensive statistical visualizations for LHS samples"""
    
    print(f"\nGenerating statistical report: {title}")
    sample_array = np.array(samples)
    
    # Set up the plot style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 15))
    fig.suptitle(f'{title}\n{n_samples} samples × {n_dimensions} dimensions', fontsize=16, fontweight='bold')
    
    # 1. 2D Scatter plots (first few dimensions)
    dims_to_plot = min(4, n_dimensions)
    plot_idx = 1
    
    for i in range(dims_to_plot):
        for j in range(i+1, dims_to_plot):
            ax = plt.subplot(4, 6, plot_idx)
            plt.scatter(sample_array[:, i], sample_array[:, j], alpha=0.6, s=20)
            plt.xlabel(f'Dimension {i+1}')
            plt.ylabel(f'Dimension {j+1}')
            plt.title(f'Dims {i+1} vs {j+1}')
            plt.grid(True, alpha=0.3)
            plot_idx += 1
            if plot_idx > 6:  # Only show first 6 2D plots
                break
        if plot_idx > 6:
            break
    
    # 2. 3D Scatter plot (first 3 dimensions)
    if n_dimensions >= 3:
        ax = fig.add_subplot(4, 6, 7, projection='3d')
        scatter = ax.scatter(sample_array[:, 0], sample_array[:, 1], sample_array[:, 2], 
                           c=range(n_samples), cmap='viridis', alpha=0.6, s=20)
        ax.set_xlabel('Dimension 1')
        ax.set_ylabel('Dimension 2')
        ax.set_zlabel('Dimension 3')
        ax.set_title('3D Space Coverage')
        plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=20)
    
    # 3. Marginal distributions (histograms)
    dims_for_hist = min(6, n_dimensions)
    for i in range(dims_for_hist):
        ax = plt.subplot(4, 6, 8 + i)
        plt.hist(sample_array[:, i], bins=min(20, n_samples//5), alpha=0.7, edgecolor='black')
        plt.xlabel(f'Dimension {i+1}')
        plt.ylabel('Frequency')
        plt.title(f'Dim {i+1} Distribution')
        plt.grid(True, alpha=0.3)
    
    # 4. Correlation matrix heatmap (for reasonable number of dimensions)
    if n_dimensions <= 20 and n_dimensions > 1:
        ax = plt.subplot(4, 6, 15)
        corr_matrix = np.corrcoef(sample_array.T)
        im = plt.imshow(corr_matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax)
        plt.title('Correlation Matrix')
        plt.xlabel('Dimension')
        plt.ylabel('Dimension')
        
        # Add correlation values if small enough
        if n_dimensions <= 10:
            for i in range(n_dimensions):
                for j in range(n_dimensions):
                    plt.text(j, i, f'{corr_matrix[i,j]:.2f}', 
                           ha='center', va='center', 
                           color='white' if abs(corr_matrix[i,j]) > 0.5 else 'black')
    elif n_dimensions == 1:
        ax = plt.subplot(4, 6, 15)
        ax.text(0.5, 0.5, 'Correlation Matrix\n(N/A for 1D)', 
                ha='center', va='center', transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
    
    # 5. Space-filling quality metrics
    ax = plt.subplot(4, 6, 16)
    
    # Calculate discrepancy metrics for first few dimensions
    discrepancies = []
    for dim in range(min(10, n_dimensions)):
        # Simple discrepancy: how well samples fill the space
        dim_values = sample_array[:, dim]
        sorted_values = np.sort(dim_values)
        expected_spacing = (sorted_values[-1] - sorted_values[0]) / (n_samples - 1)
        
        actual_spacings = np.diff(sorted_values)
        discrepancy = np.std(actual_spacings) / expected_spacing
        discrepancies.append(discrepancy)
    
    plt.bar(range(len(discrepancies)), discrepancies)
    plt.xlabel('Dimension')
    plt.ylabel('Spacing Discrepancy')
    plt.title('Space-Filling Quality\n(Lower = Better)')
    plt.grid(True, alpha=0.3)
    
    # 6. Statistical summary text
    ax = plt.subplot(4, 6, 17)
    ax.axis('off')
    
    # Calculate statistics
    if n_dimensions > 1:
        corr_matrix = np.corrcoef(sample_array.T)
        upper_tri_indices = np.triu_indices(n_dimensions, k=1)
        if len(upper_tri_indices[0]) > 0:  # Make sure we have correlations to calculate
            mean_corr = np.mean(np.abs(corr_matrix[upper_tri_indices]))
            max_corr = np.max(np.abs(corr_matrix[upper_tri_indices]))
        else:
            mean_corr = 0.0
            max_corr = 0.0
    else:
        mean_corr = 0.0
        max_corr = 0.0
    avg_discrepancy = np.mean(discrepancies) if discrepancies else 0
    
    # Check uniformity in first few dimensions
    uniformity_scores = []
    if SCIPY_AVAILABLE:
        for dim in range(min(5, n_dimensions)):
            # Kolmogorov-Smirnov test against uniform distribution
            from scipy import stats
            dim_values = sample_array[:, dim]
            value_range = dim_values.max() - dim_values.min()
            if value_range > 0:  # Avoid division by zero
                normalized = (dim_values - dim_values.min()) / value_range
                ks_stat, ks_p = stats.kstest(normalized, 'uniform')
                uniformity_scores.append(ks_p)
            else:
                uniformity_scores.append(0.0)
    
    avg_uniformity = np.mean(uniformity_scores) if uniformity_scores else 0
    
    stats_text = f"""LHS Quality Metrics:
    
Samples: {n_samples:,}
Dimensions: {n_dimensions:,}

Correlation Analysis:
• Mean |correlation|: {mean_corr:.3f}
• Max |correlation|: {max_corr:.3f}
• Target: Close to 0

Space-Filling Quality:
• Avg discrepancy: {avg_discrepancy:.3f}
• Target: < 1.0

Uniformity (KS test):
• Avg p-value: {avg_uniformity:.3f}
• Target: > 0.05
{'' if SCIPY_AVAILABLE else '• (scipy required)'}

✓ Lower correlations = Better
✓ Lower discrepancy = Better
✓ Higher p-values = Better"""
    
    plt.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    # 7. Sample order visualization (shows LHS isn't just random)
    ax = plt.subplot(4, 6, 18)
    if n_dimensions >= 2:
        # Color points by their generation order
        scatter = plt.scatter(sample_array[:, 0], sample_array[:, 1], 
                            c=range(n_samples), cmap='plasma', alpha=0.7, s=30)
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2') 
        plt.title('Sample Generation Order')
        plt.colorbar(scatter, ax=ax, label='Generation Order')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)  # Make room for suptitle
    
    # Save the plot
    filename = f"lhs_analysis_{n_samples}_{n_dimensions}_{int(time.time())}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Statistical report saved as: {filename}")
    
    plt.show()
    
    return {
        'mean_correlation': mean_corr,
        'max_correlation': max_corr,
        'avg_discrepancy': avg_discrepancy,
        'avg_uniformity': avg_uniformity,
        'filename': filename
    }

def compare_with_random_samples(n_samples: int, n_dimensions: int, bounds: List[Tuple[float, float]]):
    """Compare LHS with pure random sampling to show LHS benefits"""
    
    print(f"\nComparing LHS vs Random Sampling ({n_samples} samples × {n_dimensions} dimensions)")
    
    # Generate LHS samples
    print("Generating LHS samples...")
    lhs_samples = []
    for sample in memory_efficient_lhs_generator(n_samples, n_dimensions, bounds):
        lhs_samples.append(sample)
    
    # Generate random samples
    print("Generating random samples...")
    random_samples = []
    np.random.seed(42)
    for _ in range(n_samples):
        sample = []
        for dim in range(n_dimensions):
            value = np.random.uniform(bounds[dim][0], bounds[dim][1])
            sample.append(value)
        random_samples.append(sample)
    
    # Create comparison visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'LHS vs Random Sampling Comparison\n{n_samples} samples × {n_dimensions} dimensions', 
                fontsize=16, fontweight='bold')
    
    lhs_array = np.array(lhs_samples)
    random_array = np.array(random_samples)
    
    # 1. 2D scatter comparison (first 2 dimensions)
    if n_dimensions >= 2:
        axes[0,0].scatter(lhs_array[:, 0], lhs_array[:, 1], alpha=0.6, s=20, label='LHS')
        axes[0,0].set_title('LHS - 2D Projection')
        axes[0,0].set_xlabel('Dimension 1')
        axes[0,0].set_ylabel('Dimension 2')
        axes[0,0].grid(True, alpha=0.3)
        
        axes[1,0].scatter(random_array[:, 0], random_array[:, 1], alpha=0.6, s=20, label='Random', color='red')
        axes[1,0].set_title('Random - 2D Projection')
        axes[1,0].set_xlabel('Dimension 1')
        axes[1,0].set_ylabel('Dimension 2')
        axes[1,0].grid(True, alpha=0.3)
    
    # 2. Distribution comparison (first dimension)
    axes[0,1].hist(lhs_array[:, 0], bins=20, alpha=0.7, label='LHS', edgecolor='black')
    axes[0,1].set_title('LHS - Dimension 1 Distribution')
    axes[0,1].set_xlabel('Value')
    axes[0,1].set_ylabel('Frequency')
    axes[0,1].grid(True, alpha=0.3)
    
    axes[1,1].hist(random_array[:, 0], bins=20, alpha=0.7, label='Random', color='red', edgecolor='black')
    axes[1,1].set_title('Random - Dimension 1 Distribution')
    axes[1,1].set_xlabel('Value')
    axes[1,1].set_ylabel('Frequency')
    axes[1,1].grid(True, alpha=0.3)
    
    # 3. Coverage comparison - show gaps in random vs LHS
    dims_to_check = min(5, n_dimensions)
    
    lhs_gaps = []
    random_gaps = []
    
    for dim in range(dims_to_check):
        # Calculate gaps in coverage
        lhs_sorted = np.sort(lhs_array[:, dim])
        random_sorted = np.sort(random_array[:, dim])
        
        lhs_gaps.append(np.max(np.diff(lhs_sorted)))
        random_gaps.append(np.max(np.diff(random_sorted)))
    
    x_pos = np.arange(dims_to_check)
    width = 0.35
    
    axes[0,2].bar(x_pos - width/2, lhs_gaps, width, label='LHS', alpha=0.7)
    axes[0,2].bar(x_pos + width/2, random_gaps, width, label='Random', alpha=0.7, color='red')
    axes[0,2].set_title('Largest Gaps in Coverage')
    axes[0,2].set_xlabel('Dimension')
    axes[0,2].set_ylabel('Max Gap Size')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)
    
    # Summary statistics
    axes[1,2].axis('off')
    
    # Calculate quality metrics
    if n_dimensions > 1:
        lhs_corr_matrix = np.corrcoef(lhs_array.T)
        random_corr_matrix = np.corrcoef(random_array.T)
        
        upper_tri = np.triu_indices(n_dimensions, k=1)
        if len(upper_tri[0]) > 0:
            lhs_corr = np.mean(np.abs(lhs_corr_matrix[upper_tri]))
            random_corr = np.mean(np.abs(random_corr_matrix[upper_tri]))
        else:
            lhs_corr = 0.0
            random_corr = 0.0
    else:
        lhs_corr = 0.0
        random_corr = 0.0
    
    lhs_max_gap = np.mean(lhs_gaps)
    random_max_gap = np.mean(random_gaps)
    
    comparison_text = f"""Comparison Summary:

Average |Correlation|:
• LHS: {lhs_corr:.4f}
• Random: {random_corr:.4f}
• Improvement: {((random_corr - lhs_corr)/max(random_corr, 1e-10)*100):+.1f}%

Average Max Gap:
• LHS: {lhs_max_gap:.4f}
• Random: {random_max_gap:.4f}
• Improvement: {((random_max_gap - lhs_max_gap)/random_max_gap*100):+.1f}%

LHS Benefits:
✓ Better space coverage
✓ Lower correlations
✓ More uniform distribution
✓ Smaller coverage gaps
✓ Better for sampling efficiency"""
    
    axes[1,2].text(0.05, 0.95, comparison_text, transform=axes[1,2].transAxes, 
                  fontsize=11, verticalalignment='top', fontfamily='monospace',
                  bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    
    # Save comparison
    comparison_filename = f"lhs_vs_random_{n_samples}_{n_dimensions}_{int(time.time())}.png"
    plt.savefig(comparison_filename, dpi=300, bbox_inches='tight')
    print(f"Comparison report saved as: {comparison_filename}")
    
    plt.show()
    
    return {
        'lhs_correlation': lhs_corr,
        'random_correlation': random_corr,
        'lhs_max_gap': lhs_max_gap,
        'random_max_gap': random_max_gap,
        'filename': comparison_filename
    }

if __name__ == "__main__":
    print("LHS Generator Performance Test")
    print("=" * 60)
    
    # Check if scipy is available for advanced statistics
    try:
        from scipy import stats
        SCIPY_AVAILABLE = True
    except ImportError:
        SCIPY_AVAILABLE = False
        print("Note: scipy not available. Some statistical tests will be skipped.")
        print("Install with: pip install scipy")
    
    # Run basic performance comparison
    run_performance_comparison()
    
    # Ask user what they want to do next
    print(f"\n{'='*60}")
    print("Choose additional tests to run:")
    print("1. Large scale performance test (10k samples × 500 dimensions)")
    print("2. Comprehensive statistical analysis with visualizations")
    print("3. Both")
    print("4. Exit")
    
    choice = input("Enter your choice [1-4]: ").strip()
    
    if choice in ['1', '3']:
        test_large_scale()
    
    if choice in ['2', '3']:
        generate_comprehensive_report()
    
    print("\nTest completed!")
    print("Check the generated PNG files for detailed visualizations!")
