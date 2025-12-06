from fpdf import FPDF
import matplotlib.pyplot as plt
import pandas as pd
import os
import tempfile

class ResearchReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Advan Calibrator - Research Report', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('Arial', '', 11)
        self.multi_cell(0, 10, body)
        self.ln()

    def add_plot(self, plot_path, w=180):
        self.image(plot_path, w=w)
        self.ln()

def generate_report(df_results: pd.DataFrame, quality_score: float, output_path: str = "report.pdf"):
    pdf = ResearchReport()
    pdf.add_page()
    
    # 1. Methodology
    pdf.chapter_title("1. Methodology")
    pdf.chapter_body(
        "This report presents the calibration results for foot traffic data. "
        "We utilize a State-Space Model (Kalman Filter) to fuse noisy panel data "
        "with high-fidelity anchor transactions. The model estimates the latent 'True Traffic' "
        "state and dynamically corrects for panel bias."
    )
    
    # 2. Backtest Results
    pdf.chapter_title("2. Backtest Results")
    pdf.chapter_body(
        f"The model was backtested against historical data. "
        f"The estimated Panel Quality Score is {quality_score:.4f} (Higher is better). "
        "The plot below shows the Raw Panel Data vs. the Calibrated Traffic."
    )
    
    # Generate Plot
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmpfile:
        plt.figure(figsize=(10, 6))
        plt.plot(df_results['date'], df_results['panel_traffic'], label='Raw Panel Data', alpha=0.5, color='gray')
        plt.plot(df_results['date'], df_results['calibrated_traffic'], label='Calibrated Traffic', color='blue', linewidth=2)
        plt.plot(df_results['date'], df_results['anchor_data'], label='Anchor Data', linestyle='--', color='green', alpha=0.7)
        plt.legend()
        plt.title("Traffic Calibration Results")
        plt.xlabel("Date")
        plt.ylabel("Traffic Index")
        plt.grid(True, alpha=0.3)
        plt.savefig(tmpfile.name)
        plt.close()
        
        pdf.add_plot(tmpfile.name)
        os.unlink(tmpfile.name)

    # 3. Client Use Cases
    pdf.chapter_title("3. Client Use Cases")
    pdf.chapter_body(
        "- **Real Estate**: More accurate site selection based on true footfall.\n"
        "- **Retail**: Better inventory planning by removing panel noise.\n"
        "- **Finance**: Cleaner alternative data signals for trading models."
    )
    
    pdf.output(output_path)
    return output_path
