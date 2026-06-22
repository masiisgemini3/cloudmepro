"""
Demo penggunaan Mesin Riset
Menjalankan contoh pipeline lengkap
"""

from app import MesinRiset
import os

def main():
    print("="*60)
    print("DEMO PENGGUNAAN MESIN RISET")
    print("="*60)
    
    # Inisialisasi aplikasi
    app = MesinRiset(base_path="/workspace/mesin_riset")
    
    print("\n✅ Aplikasi berhasil diinisialisasi!")
    print(f"📁 Base path: {app.base_path}")
    
    # Demo Tahap 3: Konfigurasi Output
    print("\n" + "="*60)
    print("TAHAP 3: KONFIGURASI OUTPUT (Demo)")
    print("="*60)
    app.output_type = "artikel"  # Set manual untuk demo
    print(f"Output type: {app.output_type}")
    
    # Demo Tahap 4: Harvest References (mock)
    print("\n" + "="*60)
    print("TAHAP 4: HARVEST REFERENCES (Demo dengan mock data)")
    print("="*60)
    refs_df = app.tahap4_harvest_references(
        keywords=["machine learning", "education"],
        year_range=(2020, 2024),
        doc_types=["artikel_jurnal", "conference"]
    )
    print(f"\n📊 Referensi diharvest: {len(refs_df)} dokumen")
    
    # Demo Tahap 9: Generate Outline
    print("\n" + "="*60)
    print("TAHAP 9: GENERATE OUTLINE (Demo)")
    print("="*60)
    outline = app.tahap9_generate_outline(mode="ai_auto")
    print(f"\n📝 Outline generated: {list(outline.keys())}")
    
    print("\n" + "="*60)
    print("DEMO SELESAI")
    print("="*60)
    print("\n📂 File yang dihasilkan:")
    for root, dirs, files in os.walk(app.base_path):
        level = root.replace(str(app.base_path), '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        subindent = ' ' * 2 * (level + 1)
        for file in files[:5]:  # Show max 5 files per folder
            print(f'{subindent}{file}')
    
    return app

if __name__ == "__main__":
    app = main()
