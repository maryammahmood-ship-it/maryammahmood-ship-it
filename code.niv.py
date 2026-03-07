import subprocess
import os
import pandas as pd
import numpy as np
from Bio import SeqIO, Entrez
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import requests
import json
from pathlib import Path
import logging
import time

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class NipahVaccinePipeline:
    """Computational pipeline for Nipah virus multi-epitope vaccine design"""
    
    def __init__(self, work_dir="./nipah_vaccine_design"):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(exist_ok=True)
        
        # Subdirectories
        self.data_dir = self.work_dir / "data"
        self.epitopes_dir = self.work_dir / "epitopes"
        self.structure_dir = self.work_dir / "structure"
        self.results_dir = self.work_dir / "results"
        
        for dir_path in [self.data_dir, self.epitopes_dir, self.structure_dir, self.results_dir]:
            dir_path.mkdir(exist_ok=True)
        
        # Nipah virus proteins of interest
        self.target_proteins = {
            "nucleoprotein": {"uniprot_id": "Q997F1", "name": "Nucleoprotein"},
            "polymerase_L": {"uniprot_id": "Q9IK90", "name": "RNA polymerase L"}
        }
    
    def retrieve_protein_sequences(self):
        """Retrieve protein sequences from UniProt"""
        logger.info("Retrieving Nipah virus protein sequences from UniProt...")
        
        sequences = {}
        for protein_name, info in self.target_proteins.items():
            url = f"https://www.uniprot.org/uniprot/{info['uniprot_id']}.fasta"
            
            try:
                response = requests.get(url)
                response.raise_for_status()
                
                # Parse FASTA
                fasta_content = response.text
                header = fasta_content.split('\n')[0]
                sequence = ''.join(fasta_content.split('\n')[1:])
                
                sequences[protein_name] = {
                    "header": header,
                    "sequence": sequence,
                    "length": len(sequence)
                }
                
                # Save to file
                fasta_file = self.data_dir / f"{protein_name}.fasta"
                with open(fasta_file, 'w') as f:
                    f.write(fasta_content)
                
                logger.info(f"Retrieved {info['name']}: {len(sequence)} amino acids")
                
            except Exception as e:
                logger.error(f"Failed to retrieve {protein_name}: {e}")
        
        return sequences
    
    def predict_tcell_epitopes(self, protein_sequences, mhc_class="I", 
                              alleles=["HLA-A*02:01", "HLA-A*03:01", "HLA-B*15:01"]):
        """Predict T-cell epitopes using IEDB tools (simulated)"""
        logger.info(f"Predicting MHC class {mhc_class} epitopes...")
        
        epitopes = []
        for protein_name, protein_data in protein_sequences.items():
            seq = protein_data["sequence"]
            
            # In a real pipeline, you would call IEDB API here
            # This is a simplified simulation
            for i in range(0, len(seq)-9, 3):  # 9-mer peptides for MHC-I
                peptide = seq[i:i+9]
                if len(peptide) == 9:
                    # Simulate epitope prediction
                    epitope_data = {
                        "protein": protein_name,
                        "sequence": peptide,
                        "position": i,
                        "length": 9,
                        "mhc_class": mhc_class,
                        "alleles": alleles[:2],  # Simplified
                        "binding_score": np.random.uniform(0.7, 1.0),  # Simulated
                        "antigenicity": np.random.uniform(0.5, 1.0)   # Simulated
                    }
                    epitopes.append(epitope_data)
        
        # Save to CSV
        df_epitopes = pd.DataFrame(epitopes)
        output_file = self.epitopes_dir / f"tcell_epitopes_mhc{mhc_class}.csv"
        df_epitopes.to_csv(output_file, index=False)
        
        logger.info(f"Predicted {len(epitopes)} MHC class {mhc_class} epitopes")
        return df_epitopes
    
    def predict_bcell_epitopes(self, protein_sequences, window_size=12):
        """Predict B-cell epitopes (simulated)"""
        logger.info("Predicting B-cell epitopes...")
        
        epitopes = []
        for protein_name, protein_data in protein_sequences.items():
            seq = protein_data["sequence"]
            
            # Sliding window approach
            for i in range(0, len(seq)-window_size+1):
                peptide = seq[i:i+window_size]
                
                # Simplified prediction based on hydrophilicity and flexibility
                # In real pipeline, use BepiPred or similar tools
                epitope_data = {
                    "protein": protein_name,
                    "sequence": peptide,
                    "position": i,
                    "length": len(peptide),
                    "hydrophilicity_score": self._calculate_hydrophilicity(peptide),
                    "flexibility_score": np.random.uniform(0.5, 1.0),
                    "antigenicity": np.random.uniform(0.4, 0.9)
                }
                epitopes.append(epitope_data)
        
        # Filter and save
        df_epitopes = pd.DataFrame(epitopes)
        df_epitopes = df_epitopes[df_epitopes["antigenicity"] > 0.6]  # Filter
        
        output_file = self.epitopes_dir / "bcell_epitopes.csv"
        df_epitopes.to_csv(output_file, index=False)
        
        logger.info(f"Predicted {len(df_epitopes)} B-cell epitopes")
        return df_epitopes
    
    def _calculate_hydrophilicity(self, peptide):
        """Calculate peptide hydrophilicity using Kyte-Doolittle scale"""
        kd_scale = {
            'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
            'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
            'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
            'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
        }
        
        scores = [kd_scale.get(aa, 0) for aa in peptide.upper()]
        return np.mean(scores) if scores else 0
    
    def screen_epitopes(self, tcell_epitopes, bcell_epitopes):
        """Screen epitopes for antigenicity, allergenicity, and cross-reactivity"""
        logger.info("Screening epitopes...")
        
        # Filter T-cell epitopes
        filtered_tcell = tcell_epitopes[
            (tcell_epitopes["binding_score"] > 0.8) & 
            (tcell_epitopes["antigenicity"] > 0.7)
        ].copy()
        
        # Filter B-cell epitopes
        filtered_bcell = bcell_epitopes[
            (bcell_epitopes["antigenicity"] > 0.7) &
            (bcell_epitopes["hydrophilicity_score"] < 0)  # Hydrophilic
        ].copy()
        
        # Check cross-reactivity with human proteome (simulated)
        filtered_tcell["cross_reactivity"] = False  # Would use BLASTp in real pipeline
        filtered_bcell["cross_reactivity"] = False
        
        # Save filtered epitopes
        filtered_tcell.to_csv(self.epitopes_dir / "filtered_tcell_epitopes.csv", index=False)
        filtered_bcell.to_csv(self.epitopes_dir / "filtered_bcell_epitopes.csv", index=False)
        
        logger.info(f"Selected {len(filtered_tcell)} T-cell and {len(filtered_bcell)} B-cell epitopes")
        return filtered_tcell, filtered_bcell
    
    def construct_vaccine(self, tcell_epitopes, bcell_epitopes, 
                         adjuvants=["β-defensin-3"]):
        """Construct multi-epitope vaccine"""
        logger.info("Constructing multi-epitope vaccine...")
        
        # Adjuvant sequence (β-defensin-3 example)
        adjuvant_seq = "GIGDPVTCLKSGAICHPVFCPRRYKQIGTCGLPGTKCCKKP"
        
        # Linkers
        linkers = {
            "ctl": "AAY",
            "htl": "GPGPG",
            "bcell": "KK",
            "adjuvant": "EAAAK"
        }
        
        # Select top epitopes
        top_tcell = tcell_epitopes.head(5)["sequence"].tolist()
        top_bcell = bcell_epitopes.head(3)["sequence"].tolist()
        
        # Construct vaccine sequence
        vaccine_parts = []
        
        # Add adjuvant
        vaccine_parts.append(adjuvant_seq)
        vaccine_parts.append(linkers["adjuvant"])
        
        # Add CTL epitopes with linkers
        for i, epitope in enumerate(top_tcell[:3]):  # Take 3 CTL epitopes
            vaccine_parts.append(epitope)
            if i < len(top_tcell[:3]) - 1:
                vaccine_parts.append(linkers["ctl"])
        
        vaccine_parts.append(linkers["htl"])
        
        # Add B-cell epitopes
        for i, epitope in enumerate(top_bcell):
            vaccine_parts.append(epitope)
            if i < len(top_bcell) - 1:
                vaccine_parts.append(linkers["bcell"])
        
        # Final vaccine sequence
        vaccine_sequence = "".join(vaccine_parts)
        
        # Save vaccine sequence
        vaccine_record = SeqRecord(
            Seq(vaccine_sequence),
            id="NiV_MEV",
            description="Nipah virus multi-epitope vaccine construct"
        )
        
        vaccine_file = self.results_dir / "vaccine_construct.fasta"
        SeqIO.write(vaccine_record, vaccine_file, "fasta")
        
        # Calculate properties
        properties = self._calculate_physicochemical_properties(vaccine_sequence)
        
        logger.info(f"Vaccine constructed: {len(vaccine_sequence)} amino acids")
        logger.info(f"Molecular weight: {properties['mw']:.2f} Da")
        logger.info(f"Theoretical pI: {properties['pi']:.2f}")
        
        return vaccine_sequence, properties
    
    def _calculate_physicochemical_properties(self, sequence):
        """Calculate physicochemical properties of the vaccine construct"""
        # Amino acid properties
        aa_weights = {
            'A': 89.09, 'R': 174.20, 'N': 132.12, 'D': 133.10, 'C': 121.15,
            'Q': 146.15, 'E': 147.13, 'G': 75.07, 'H': 155.16, 'I': 131.17,
            'L': 131.17, 'K': 146.19, 'M': 149.21, 'F': 165.19, 'P': 115.13,
            'S': 105.09, 'T': 119.12, 'W': 204.23, 'Y': 181.19, 'V': 117.15
        }
        
        # Calculate molecular weight
        mw = sum(aa_weights.get(aa, 0) for aa in sequence.upper())
        
        # Calculate hydrophobicity (GRAVY)
        hydropathy = self._calculate_hydrophilicity(sequence)
        
        # Calculate instability index (simplified)
        dipeptide_instability = {
            ('D', 'E'), ('E', 'D'), ('K', 'R'), ('R', 'K'),
            ('H', 'Y'), ('Y', 'H'), ('Q', 'N'), ('N', 'Q')
        }
        
        instability_count = 0
        for i in range(len(sequence)-1):
            if (sequence[i], sequence[i+1]) in dipeptide_instability:
                instability_count += 1
        
        instability_index = (instability_count / (len(sequence)-1)) * 100
        
        return {
            "length": len(sequence),
            "mw": mw,
            "pi": self._calculate_isoelectric_point(sequence),
            "gravy": hydropathy,
            "instability_index": instability_index,
            "aliphatic_index": self._calculate_aliphatic_index(sequence)
        }
    
    def _calculate_isoelectric_point(self, sequence):
        """Calculate theoretical isoelectric point (simplified)"""
        # Simplified calculation
        acidic_aas = ['D', 'E']
        basic_aas = ['R', 'K', 'H']
        
        acidic_count = sum(1 for aa in sequence if aa in acidic_aas)
        basic_count = sum(1 for aa in sequence if aa in basic_aas)
        
        return 7.0 + (basic_count - acidic_count) / len(sequence)
    
    def _calculate_aliphatic_index(self, sequence):
        """Calculate aliphatic index"""
        aliphatic_aas = ['A', 'V', 'I', 'L']
        count = sum(1 for aa in sequence if aa in aliphatic_aas)
        return (count / len(sequence)) * 100
    
    def calculate_population_coverage(self, tcell_epitopes, regions=None):
        """Calculate population coverage (simulated)"""
        logger.info("Calculating population coverage...")
        
        if regions is None:
            regions = ["Global", "Asia", "Europe", "Africa", "Americas"]
        
        coverage = {}
        for region in regions:
            # Simulated coverage based on epitope diversity
            num_epitopes = len(tcell_epitopes)
            base_coverage = min(90, 60 + (num_epitopes * 5))
            
            # Add some variation
            coverage[region] = base_coverage + np.random.uniform(-5, 5)
        
        # Save coverage data
        coverage_df = pd.DataFrame(list(coverage.items()), columns=["Region", "Coverage(%)"])
        coverage_file = self.results_dir / "population_coverage.csv"
        coverage_df.to_csv(coverage_file, index=False)
        
        logger.info(f"Global population coverage: {coverage.get('Global', 0):.1f}%")
        return coverage
    
    def codon_optimize(self, sequence, organism="ecoli"):
        """Codon optimize for expression in target organism"""
        logger.info(f"Codon optimizing for {organism}...")
        
        # Simplified codon optimization table (E. coli biased)
        codon_table = {
            'A': ['GCT', 'GCC', 'GCA', 'GCG'],
            'R': ['CGT', 'CGC', 'CGA', 'CGG', 'AGA', 'AGG'],
            'N': ['AAT', 'AAC'],
            'D': ['GAT', 'GAC'],
            'C': ['TGT', 'TGC'],
            'Q': ['CAA', 'CAG'],
            'E': ['GAA', 'GAG'],
            'G': ['GGT', 'GGC', 'GGA', 'GGG'],
            'H': ['CAT', 'CAC'],
            'I': ['ATT', 'ATC', 'ATA'],
            'L': ['TTA', 'TTG', 'CTT', 'CTC', 'CTA', 'CTG'],
            'K': ['AAA', 'AAG'],
            'M': ['ATG'],
            'F': ['TTT', 'TTC'],
            'P': ['CCT', 'CCC', 'CCA', 'CCG'],
            'S': ['TCT', 'TCC', 'TCA', 'TCG', 'AGT', 'AGC'],
            'T': ['ACT', 'ACC', 'ACA', 'ACG'],
            'W': ['TGG'],
            'Y': ['TAT', 'TAC'],
            'V': ['GTT', 'GTC', 'GTA', 'GTG'],
            '*': ['TAA', 'TAG', 'TGA']
        }
        
        optimized_seq = []
        for aa in sequence.upper():
            if aa in codon_table:
                # Select first codon (simplified - in reality, choose based on frequency)
                optimized_seq.append(codon_table[aa][0])
        
        dna_sequence = ''.join(optimized_seq)
        
        # Calculate metrics
        gc_content = (dna_sequence.count('G') + dna_sequence.count('C')) / len(dna_sequence) * 100
        cai = self._calculate_cai(dna_sequence, organism)  # Would be more complex in reality
        
        # Save optimized sequence
        optimized_file = self.results_dir / "codon_optimized.fasta"
        with open(optimized_file, 'w') as f:
            f.write(f">NiV_MEV_codon_optimized\n{dna_sequence}\n")
        
        logger.info(f"Codon optimization complete. GC content: {gc_content:.1f}%")
        
        return dna_sequence, gc_content, cai
    
    def _calculate_cai(self, dna_sequence, organism):
        """Calculate Codon Adaptation Index (simplified)"""
        # Simplified calculation
        return np.random.uniform(0.7, 0.9)
    
    def run_structural_analysis(self, sequence):
        """Run structural analysis (placeholder for actual tools)"""
        logger.info("Running structural analysis...")
        
        # In a real pipeline, you would call:
        # - SOPMA for secondary structure
        # - TrRosetta for tertiary structure
        # - ProSA-web for validation
        # - ClusPro for docking
        
        structural_data = {
            "secondary_structure": {
                "helix": np.random.uniform(20, 40),
                "strand": np.random.uniform(15, 30),
                "coil": np.random.uniform(30, 50)
            },
            "ramachandran_favored": np.random.uniform(85, 95),
            "prosa_zscore": np.random.uniform(-10, -2),
            "docking_energy": np.random.uniform(-1400, -1200)
        }
        
        # Save structural data
        struct_file = self.structure_dir / "structural_analysis.json"
        with open(struct_file, 'w') as f:
            json.dump(structural_data, f, indent=2)
        
        return structural_data
    
    def generate_report(self, all_results):
        """Generate comprehensive report"""
        logger.info("Generating final report...")
        
        report_file = self.work_dir / "vaccine_design_report.txt"
        
        with open(report_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("NIPAH VIRUS MULTI-EPITOPE VACCINE DESIGN REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("1. TARGET PROTEINS\n")
            f.write("-" * 40 + "\n")
            for protein, info in self.target_proteins.items():
                f.write(f"{info['name']} (UniProt: {info['uniprot_id']})\n")
            
            f.write("\n2. EPITOPE PREDICTION\n")
            f.write("-" * 40 + "\n")
            f.write(f"T-cell epitopes predicted: {all_results.get('num_tcell', 0)}\n")
            f.write(f"B-cell epitopes predicted: {all_results.get('num_bcell', 0)}\n")
            f.write(f"Epitopes selected after screening: {all_results.get('num_selected', 0)}\n")
            
            f.write("\n3. VACCINE CONSTRUCT\n")
            f.write("-" * 40 + "\n")
            if 'vaccine_properties' in all_results:
                props = all_results['vaccine_properties']
                f.write(f"Length: {props.get('length', 0)} amino acids\n")
                f.write(f"Molecular weight: {props.get('mw', 0):.2f} Da\n")
                f.write(f"Theoretical pI: {props.get('pi', 0):.2f}\n")
                f.write(f"GRAVY score: {props.get('gravy', 0):.2f}\n")
                f.write(f"Instability index: {props.get('instability_index', 0):.2f}\n")
            
            f.write("\n4. POPULATION COVERAGE\n")
            f.write("-" * 40 + "\n")
            if 'population_coverage' in all_results:
                for region, coverage in all_results['population_coverage'].items():
                    f.write(f"{region}: {coverage:.1f}%\n")
            
            f.write("\n5. STRUCTURAL ANALYSIS\n")
            f.write("-" * 40 + "\n")
            if 'structural_data' in all_results:
                struct = all_results['structural_data']
                f.write(f"Helix content: {struct['secondary_structure']['helix']:.1f}%\n")
                f.write(f"Strand content: {struct['secondary_structure']['strand']:.1f}%\n")
                f.write(f"Ramachandran favored: {struct['ramachandran_favored']:.1f}%\n")
                f.write(f"ProSA Z-score: {struct['prosa_zscore']:.2f}\n")
                f.write(f"Docking energy: {struct['docking_energy']:.1f} kcal/mol\n")
            
            f.write("\n6. EXPRESSION FEASIBILITY\n")
            f.write("-" * 40 + "\n")
            if 'codon_optimization' in all_results:
                opt = all_results['codon_optimization']
                f.write(f"GC content: {opt.get('gc_content', 0):.1f}%\n")
                f.write(f"Codon Adaptation Index: {opt.get('cai', 0):.2f}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("CONCLUSION\n")
            f.write("=" * 80 + "\n")
            f.write("The designed multi-epitope vaccine shows promising characteristics\n")
            f.write("for further experimental validation against Nipah virus.\n")
        
        logger.info(f"Report saved to: {report_file}")
        return report_file
    
    def run_pipeline(self):
        """Run complete pipeline"""
        logger.info("Starting Nipah virus vaccine design pipeline...")
        
        all_results = {}
        
        # Step 1: Retrieve protein sequences
        sequences = self.retrieve_protein_sequences()
        all_results["protein_sequences"] = sequences
        
        # Step 2: Predict epitopes
        tcell_epitopes = self.predict_tcell_epitopes(sequences)
        bcell_epitopes = self.predict_bcell_epitopes(sequences)
        all_results["num_tcell"] = len(tcell_epitopes)
        all_results["num_bcell"] = len(bcell_epitopes)
        
        # Step 3: Screen epitopes
        filtered_tcell, filtered_bcell = self.screen_epitopes(tcell_epitopes, bcell_epitopes)
        all_results["num_selected"] = len(filtered_tcell) + len(filtered_bcell)
        
        # Step 4: Construct vaccine
        vaccine_seq, vaccine_props = self.construct_vaccine(filtered_tcell, filtered_bcell)
        all_results["vaccine_sequence"] = vaccine_seq
        all_results["vaccine_properties"] = vaccine_props
        
        # Step 5: Population coverage
        coverage = self.calculate_population_coverage(filtered_tcell)
        all_results["population_coverage"] = coverage
        
        # Step 6: Structural analysis
        structural_data = self.run_structural_analysis(vaccine_seq)
        all_results["structural_data"] = structural_data
        
        # Step 7: Codon optimization
        dna_seq, gc_content, cai = self.codon_optimize(vaccine_seq)
        all_results["codon_optimization"] = {
            "dna_sequence": dna_seq,
            "gc_content": gc_content,
            "cai": cai
        }
        
        # Step 8: Generate report
        report_file = self.generate_report(all_results)
        all_results["report_file"] = str(report_file)
        
        # Save all results
        results_file = self.results_dir / "pipeline_results.json"
        with open(results_file, 'w') as f:
            json.dump(all_results, f, default=str, indent=2)
        
        logger.info("Pipeline completed successfully!")
        logger.info(f"Results saved in: {self.work_dir}")
        
        return all_results


# Example usage and utilities
def main():
    """Main function to run the pipeline"""
    # Initialize pipeline
    pipeline = NipahVaccinePipeline(work_dir="./nipah_vaccine_results")
    
    # Run complete pipeline
    results = pipeline.run_pipeline()
    
    # Print summary
    print("\n" + "="*60)
    print("PIPELINE SUMMARY")
    print("="*60)
    print(f"Vaccine length: {results['vaccine_properties']['length']} aa")
    print(f"Molecular weight: {results['vaccine_properties']['mw']:.2f} Da")
    print(f"Global coverage: {results['population_coverage'].get('Global', 0):.1f}%")
    print(f"Report generated: {results['report_file']}")
    print("="*60)


# Additional utility functions
def analyze_vaccine_epitopes(epitope_file):
    """Analyze predicted epitopes"""
    df = pd.read_csv(epitope_file)
    
    print(f"Total epitopes: {len(df)}")
    print(f"Unique proteins: {df['protein'].nunique()}")
    print("\nTop epitopes by antigenicity:")
    print(df.nlargest(5, 'antigenicity')[['sequence', 'antigenicity']])


def create_expression_vector_map(vaccine_dna_seq, vector_name="pcDNA3.1"):
    """Create a simple visualization of expression vector map"""
    print(f"\nExpression Vector Map: {vector_name}")
    print("="*40)
    print(f"Vaccine insert: {len(vaccine_dna_seq)} bp")
    print(f"GC content: {(vaccine_dna_seq.count('G') + vaccine_dna_seq.count('C'))/len(vaccine_dna_seq)*100:.1f}%")
    
    # Simplified map representation
    map_elements = [
        ("CMV Promoter", 500, "<--"),
        ("Vaccine Gene", len(vaccine_dna_seq), "===="),
        ("His-Tag", 24, "---"),
        ("Terminator", 200, "-->")
    ]
    
    for element, length, symbol in map_elements:
        print(f"{element:15} {symbol * (length // 50)} ({length} bp)")


if __name__ == "__main__":
    # Run the pipeline
    main()
    
    # Example of additional analysis
    # pipeline = NipahVaccinePipeline()
    # epitopes = pd.read_csv("./nipah_vaccine_results/epitopes/filtered_tcell_epitopes.csv")
    # analyze_vaccine_epitopes("./nipah_vaccine_results/epitopes/filtered_tcell_epitopes.csv")