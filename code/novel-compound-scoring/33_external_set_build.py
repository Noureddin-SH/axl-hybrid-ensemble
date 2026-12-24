"""Build the external AXL inhibitor set: recent-literature compounds that are
ALL absent from the locked 3,320-compound master.

Every row is checked against `axl_master_isomeric_clean.csv` on both the flat
canonical SMILES and the InChIKey skeleton block. The skeleton check is not
optional: AB801 is held in the master as one NH tautomer of its 7-azaindazole
and appears in ChEMBL as the other, and a flat-SMILES-only comparison called it
unseen when it is not.

SMILES provenance, per row in `SMILES_source`, is one of:
  (a) the publisher's own machine-readable compound table (ACS "SMILES" file),
  (b) OPSIN resolution of the IUPAC name printed in the paper's experimental
      section, checked against the MS/HRMS or MW that the paper reports,
  (c) the PubChem record for the compound's code name.

Two compounds that a reader might expect here are deliberately absent, because
both are already in the master despite 2025/2026 publication dates: NTQ2494
itself (compound 5p) and Foley compound 68. Their series-mates are not, so the
series are represented by other members. Publication year is not a guide to
novelty; only the master check is.
"""
import os
import math
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import MolWt

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER = os.path.join(HERE, "axl_master_isomeric_clean.csv")
REFS = os.environ.get("AXL_REFS", "refs/Axl-inhibitors")

PAPERS = {
    "Hu2025Diketone": dict(
        paper="Incorporation of a rigid 1,3-diketone-containing fragment led to significantly improved AXL inhibitory activity: design, synthesis, and SAR of the anilinopyrimidine AXL inhibitors",
        journal="Molecular Diversity", year=2025, pmid="39731692",
        doi="10.1007/s11030-024-11071-9"),
    "Zhang2026NTQ2494": dict(
        paper="Discovery of NTQ2494, a potent and orally bioavailable inhibitor of AXL kinase for the treatment of human tumors",
        journal="European Journal of Medicinal Chemistry", year=2026, pmid="42150246",
        doi="10.1016/j.ejmech.2026.118955"),
    "Foley2026Azaindazole": dict(
        paper="Discovery and Characterization of Potent, Selective, and Orally Bioavailable 7-Azaindazole AXL Receptor Tyrosine Kinase Inhibitors",
        journal="Journal of Medicinal Chemistry", year=2025, pmid="40407249",
        doi="10.1021/acs.jmedchem.5c00238"),
    "Zhang2025Gilteritinib": dict(
        paper="Antitumor activity of gilteritinib, an inhibitor of AXL, in human solid tumors",
        journal="Cell Death Discovery", year=2025, pmid="40157901",
        doi="10.1038/s41420-025-02417-9"),
    "Mikolajczyk2026CPL423": dict(
        paper="Preclinical evaluation of CPL423: a novel potent small-molecule inhibitor of TAM family and FLT3 kinase for cancer therapy",
        journal="Frontiers in Pharmacology", year=2026, pmid="41958931",
        doi="10.3389/fphar.2026.1768167"),
    "Sun2025Pyrazolone": dict(
        paper="Structure-based drug discovery of novel penta- or hexa-bicyclo-pyrazolone derivatives as potent and selective AXL inhibitors",
        journal="RSC Medicinal Chemistry", year=2025, pmid="40881304",
        doi="10.1039/d5md00298b"),
    "Zhang2025SLC391": dict(
        paper="First-in-Human Phase I Clinical Trial of SLC-391, a Novel and Selective AXL Inhibitor, in Patients with Advanced Solid Tumours",
        journal="Pharmaceuticals", year=2025, pmid="41471387",
        doi="10.3390/ph18121898"),
    "Qin2025Pyrimidin": dict(
        paper="Identification of a 7H-pyrrolo[2,3-d]pyrimidin derivatives as selective type II c-Met/Axl inhibitors with potent antitumor efficacy",
        journal="Bioorganic Chemistry", year=2025, pmid="39864372",
        doi="10.1016/j.bioorg.2025.108187"),
    "Qian2026D228": dict(
        paper="1D228 Attenuates Sorafenib Resistance in Renal Cell Carcinoma Models by Dual Targeting c-Met and AXL",
        journal="Cells", year=2026, pmid="42645178",
        doi="10.3390/cells15161450"),
    "Chen2026SGI7079": dict(
        paper="AXL inhibitor SGI-7079 suppresses the growth of retinoblastoma via PI3K/AKT/mTOR pathway",
        journal="Experimental Eye Research", year=2026, pmid="41921849",
        doi="10.1016/j.exer.2026.110993"),
}

PDF_NAME = {"Foley2026Azaindazole": "Foley2025Azaindazole"}

ROWS = [
    dict(compound="4l", bibkey="Hu2025Diketone", ic50=0.5,
         smiles="CC(C)n1cc(C(=O)Nc2ccc(Oc3ccnc(Nc4cccc(CS(C)(=O)=O)c4)n3)cc2F)c(=O)c(-c2ccc(F)cc2)c1",
         assay="enzymatic AXL",
         note="AXL 0.5 nM; cellular BaF3/TEL-AXL IC50 < 0.2 nM. Paper's lead compound.",
         src="OPSIN from the IUPAC name in the experimental section; formula C33H29F2N5O5S and [M+H]+ 646.19 match the paper's HRMS calcd 646.1936"),
    dict(compound="11f", bibkey="Zhang2026NTQ2494", ic50=0.26,
         smiles="Cc1ccc(Nc2nc(Nc3ccc4c(c3)CC[C@@H](N3CCC5(COC5)C3)CC4)ncc2Cl)c(P(C)(C)=O)c1",
         assay="enzymatic AXL",
         note="AXL 0.26 nM (Table 3); MV-4-11 7.74 nM. Most potent compound in the paper. NOT the clinical candidate NTQ2494 (5p), which is already in the master.",
         src="OPSIN from the IUPAC name in the experimental section; [M+H]+ 566.2 matches the paper's reported MS(ESI+) 566.2"),
    dict(compound="5u", bibkey="Zhang2026NTQ2494", ic50=0.85,
         smiles="COc1c(F)ccc(Nc2nc(Nc3ccc4c(c3)CC[C@@H](N3CCCC3)CC4)ncc2Cl)c1P(C)(C)=O",
         assay="enzymatic AXL",
         note="AXL 0.85 nM (Table 6, ring-A exploration); MV-4-11 3.63 nM.",
         src="OPSIN from the IUPAC name in the experimental section; [M+H]+ 558.2 matches the paper's reported MS(ESI+) 558.2"),
    dict(compound="37", bibkey="Foley2026Azaindazole", ic50=0.64,
         smiles="C[C@@H]1CCCN1C1(C)CCc2ccc(-c3cnc4[nH]nc(-c5ccc(C(N)=O)c(Cl)c5)c4c3)cc2CC1",
         assay="AXL biochemical (high ATP)",
         note="Most potent AXL compound in the paper's SMILES table. The paper's named lead, compound 68, is already in the master.",
         src="publisher's machine-readable SMILES table, Foley2025Azaindazole_SMILES.csv"),
    dict(compound="12", bibkey="Foley2026Azaindazole", ic50=1.7,
         smiles="CC(=O)N1CCC(n2cc(-c3cnc4[nH]nc(-c5ccc6c(c5)OCCNC6=O)c4c3)cn2)CC1",
         assay="AXL biochemical (low ATP)",
         note="Different chemotype from compound 37 in the same paper (benzoxazepinone rather than benzosuberane).",
         src="publisher's machine-readable SMILES table, Foley2025Azaindazole_SMILES.csv"),
    dict(compound="gilteritinib", bibkey="Zhang2025Gilteritinib", ic50=0.73,
         smiles="CCC1=C(N=C(C(=N1)C(=O)N)NC2=CC(=C(C=C2)N3CCC(CC3)N4CCN(CC4)C)OC)NC5CCOCC5",
         assay="enzymatic AXL (value not from this paper)",
         note="AXL 0.73 nM. Absent from ChEMBL's and BindingDB's AXL sets entirely, so absent from the master for a source reason, not a curation error. The 2025 paper below is cell and in vivo only; the 0.73 nM is ChEMBL's curation of two 2024 documents and is also quoted by Mikolajczyk2026CPL423 citing Mori 2017.",
         src="PubChem CID 49803313 (name lookup, PubChem title Gilteritinib)"),
    dict(compound="CPL423", bibkey="Mikolajczyk2026CPL423", ic50=2.15,
         smiles="C=CCCNc1ncc2c(-c3ccc(CN4CCN(C)CC4)cc3)cn(C3CCC(O)CC3)c2n1",
         assay="enzymatic AXL (ADP-Glo)",
         note="AXL 2.15 nM; MERTK 0.47 nM; TYRO3 6.73 nM; FLT3 0.94 nM.",
         src="OPSIN from the IUPAC name in section 2.1; MW 474.65 matches the paper's stated 474.64"),
    dict(compound="w11", bibkey="Sun2025Pyrazolone", ic50=5.0,
         smiles="Cn1cc(-c2ccc(NC(=O)c3c4n(n(-c5ccccc5)c3=O)CCC4)cc2)c2c(N)ncnc21",
         assay="enzymatic AXL",
         note="AXL 5 nM; selective type II inhibitor across a 54-kinase panel.",
         src="OPSIN from the IUPAC name in the experimental section; formula C26H23N7O2 matches the paper's HRMS"),
    dict(compound="SLC-391", bibkey="Zhang2025SLC391", ic50=9.6,
         smiles="Nc1ncc(-c2cnn(C3CCNCC3)c2)cc1-c1nnc(CC2CC2)o1",
         assay="enzymatic AXL",
         note="AXL 9.6 nM; TYRO3 42.3 nM; MER 44 nM; type I ATP-competitive. Phase I clinical candidate.",
         src="OPSIN from the IUPAC name in the introduction; agrees independently with PubChem CID 118110201"),
    dict(compound="22a", bibkey="Qin2025Pyrimidin", ic50=10.0,
         smiles="Cc1ccc(C(=O)Nc2ccc(-c3c[nH]c4ncnc(N)c34)c(F)c2)c(=O)n1-c1ccc(F)cc1",
         assay="enzymatic AXL",
         note="AXL 10 nM; c-Met 1 nM; >100-fold selective over TYRO3 and MER. Paper's lead compound.",
         src="OPSIN from the IUPAC name in the experimental section; formula C25H18F2N6O2 matches the paper's HRMS calcd"),
    dict(compound="1D228", bibkey="Qian2026D228", ic50=None,
         smiles="[2H][C@@](C)(C1=CC=CC(=C1)C2=NC=C(C=N2)OCC3CCN(CC3)C)N4C(=O)C=CC(=N4)C5=CC=CC(=C5)C#N",
         assay="qualitative",
         note="Dual c-Met/AXL; suppresses AXL phosphorylation in sorafenib-resistant RCC; c-Met IC50 0.98 nM. No AXL enzymatic IC50 anywhere in the paper, and none in ChEMBL or BindingDB either (checked with and without the deuterium label). LEFT BLANK ON PURPOSE: it must not be scored as active. The cellular evidence is suppression of AXL phosphorylation, which can be indirect, and the compound is a Tepotinib analogue whose primary target is c-Met.",
         src="PubChem CID 156682276 (code-name lookup)"),
    dict(compound="SGI-7079", bibkey="Chen2026SGI7079", ic50=58.0,
         smiles="CC1=CNC2=NC(=NC(=C12)C3=CC=CC(=C3)CC#N)NC4=CC(=C(C=C4)N5CCN(CC5)C)F",
         assay="enzymatic AXL (value not from this paper)",
         note="AXL 58 nM. Not from the 2026 paper below, which is cell and xenograft only: the value is ChEMBL CHEMBL3809908, curated identically from two review articles (J Med Chem 2016 10.1021/acs.jmedchem.5b01273 and Eur J Med Chem 2024 10.1016/j.ejmech.2024.116475) and carried by BindingDB in two records. A third ChEMBL row reads IC50 < 1000 nM but is a cell-based assay, so it does not contradict the 58 nM enzymatic figure. Present in ChEMBL's AXL set yet still absent from the master, so the master's curation dropped it rather than never seeing it.",
         src="PubChem CID 46870258 (code-name lookup); PubChem title confirms the pyrrolo[2,3-d]pyrimidine acetonitrile structure"),
]


def skeleton(mol):
    try:
        return inchi.MolToInchiKey(mol).split("-")[0]
    except Exception:
        return None


def load_master():
    m = pd.read_csv(MASTER)
    flat, skel = set(), set()
    for s in m["Clean_Isomeric_SMILES"]:
        mm = Chem.MolFromSmiles(s)
        if mm:
            flat.add(Chem.MolToSmiles(mm, isomericSmiles=False))
            k = skeleton(mm)
            if k:
                skel.add(k)
    return m, flat, skel


def in_master(mol, flat, skel):
    f = Chem.MolToSmiles(mol, isomericSmiles=False)
    k = skeleton(mol)
    return f in flat or (k is not None and k in skel)


def main():
    master, flat, skel = load_master()
    print(f"master: {len(master)} rows, {len(flat)} flat structures, {len(skel)} skeletons")

    out = []
    for r in ROWS:
        mol = Chem.MolFromSmiles(r["smiles"])
        assert mol is not None, r["compound"]
        p = PAPERS[r["bibkey"]]
        out.append({
            "Compound": r["compound"],
            "SMILES": r["smiles"],
            "Isomeric Canonical SMILES": Chem.MolToSmiles(mol, isomericSmiles=True),
            "Activity": (f'IC50 = {r["ic50"]} nM' if r["ic50"] else "active (no numeric IC50 reported)"),
            "IC50_nM": r["ic50"],
            "pIC50": round(9 - math.log10(r["ic50"]), 3) if r["ic50"] else None,
            "Assay": r["assay"],
            "Activity_note": r["note"],
            "Molecular_formula": CalcMolFormula(mol),
            "MW": round(MolWt(mol), 2),
            "InChIKey": inchi.MolToInchiKey(mol),
            "In_locked_master": in_master(mol, flat, skel),
            "Paper": p["paper"],
            "Journal": p["journal"],
            "Year": p["year"],
            "PMID": p["pmid"],
            "DOI": p["doi"],
            "SMILES_source": r["src"],
            "Bib_key": r["bibkey"],
            "PDF": "refs/Axl-inhibitors/" + PDF_NAME.get(r["bibkey"], r["bibkey"]) + ".pdf",
        })

    df = pd.DataFrame(out)
    assert not df["In_locked_master"].any(), \
        "a row is already in the master: " + ", ".join(
            df.loc[df["In_locked_master"], "Compound"])
    assert df["InChIKey"].duplicated().sum() == 0, "duplicate structure"

    path = os.path.join(HERE, "external_axl_inhibitors_2025_2026.csv")
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print("wrote", path)
    print(df[["Compound", "Bib_key", "IC50_nM", "Molecular_formula",
              "In_locked_master"]].to_string(index=False))
    print(f"\n{len(df)} compounds, {df['Bib_key'].nunique()} papers, "
          f"{df['IC50_nM'].notna().sum()} with a numeric AXL IC50, "
          f"{(~df['In_locked_master']).sum()} absent from the master")

    # --- extended set: every new compound in the publisher's own Foley table ---
    fp = os.path.join(REFS, "Foley2025Azaindazole_SMILES.csv")
    if os.path.exists(fp):
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                f = pd.read_csv(fp, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        f.columns = [c.strip().lstrip("\ufeff") for c in f.columns]
        cols = [c for c in f.columns if c.startswith("AXL") and "Avg. IC50" in c]
        ext = []
        for _, r in f.iterrows():
            mol = Chem.MolFromSmiles(str(r["SMILES"]).strip())
            if mol is None or in_master(mol, flat, skel):
                continue
            ic50, assay = None, None
            for c in cols:
                if pd.notna(r.get(c)):
                    ic50, assay = float(r[c]) * 1e9, c
                    break
            if ic50 is None:
                continue
            ext.append({
                "Compound": f'Foley cmpd {r["Compound"]}',
                "SMILES": str(r["SMILES"]).strip(),
                "Isomeric Canonical SMILES": Chem.MolToSmiles(mol, isomericSmiles=True),
                "Activity": f"IC50 = {ic50:.3g} nM",
                "IC50_nM": ic50,
                "pIC50": round(9 - math.log10(ic50), 3),
                "Assay": assay,
                "Molecular_formula": CalcMolFormula(mol),
                "MW": round(MolWt(mol), 2),
                "InChIKey": inchi.MolToInchiKey(mol),
                "In_locked_master": False,
                "Paper": PAPERS["Foley2026Azaindazole"]["paper"],
                "DOI": PAPERS["Foley2026Azaindazole"]["doi"],
                "SMILES_source": "publisher's machine-readable SMILES table",
                "Bib_key": "Foley2026Azaindazole",
            })
        e = pd.DataFrame(ext)
        ep = os.path.join(HERE, "external_axl_extended_foley.csv")
        e.to_csv(ep, index=False, encoding="utf-8", lineterminator="\n")
        print(f"\nwrote {ep}: {len(e)} further new compounds from one paper, "
              f"IC50 {e['IC50_nM'].min():.2f} to {e['IC50_nM'].max():.0f} nM")
    else:
        e = pd.DataFrame()

    write_combined(df, e)


# short, unique, traceable labels for the combined file
TAG = {
    "Hu2025Diketone": "Hu",
    "Zhang2026NTQ2494": "NTQ",
    "Foley2026Azaindazole": "Foley",
    "Sun2025Pyrazolone": "Sun",
    "Qin2025Pyrimidin": "Qin",
}
# these carry their own recognized name, so they are not prefixed
NAMED = {"gilteritinib", "CPL423", "SLC-391", "1D228", "SGI-7079"}

ACTIVE_PIC50 = 7.0   # the paper threshold; 


def label_for(compound, bibkey):
    c = str(compound).replace("Foley cmpd ", "")
    if c in NAMED:
        return c
    tag = TAG.get(bibkey)
    return f"{tag}_{c}" if tag else c


def write_combined(primary, extended):
    """One flat file for scoring: label, structures, IC50, pIC50, class."""
    frames = []
    for d in (primary, extended):
        if len(d) == 0:
            continue
        frames.append(pd.DataFrame({
            "Label": [label_for(c, k) for c, k in zip(d["Compound"], d["Bib_key"])],
            "SMILES": d["SMILES"].values,
            "Isomeric Canonical SMILES": d["Isomeric Canonical SMILES"].values,
            "IC50_nM": d["IC50_nM"].values,
            "pIC50": d["pIC50"].values,
            "Source": d["Bib_key"].values,
            "Source_DOI": d["DOI"].values,
            "SMILES_source": d["SMILES_source"].values,
            "InChIKey": d["InChIKey"].values,
        }))
    c = pd.concat(frames, ignore_index=True)

    # compounds 37 and 12 are in both frames by design
    before = len(c)
    c = c.drop_duplicates(subset="InChIKey", keep="first").reset_index(drop=True)
    print(f"\ncombined: {before} rows -> {len(c)} unique structures "
          f"({before - len(c)} duplicate removed)")

    c["Activity_class"] = [
        "" if pd.isna(p) else ("active" if p >= ACTIVE_PIC50 else "inactive")
        for p in c["pIC50"]
    ]
    c = c[["Label", "SMILES", "Isomeric Canonical SMILES",
           "IC50_nM", "pIC50", "Activity_class",
           "Source", "Source_DOI", "SMILES_source"]]

    assert c["Label"].duplicated().sum() == 0, "duplicate label"
    path = os.path.join(HERE, "external_axl_combined_for_scoring.csv")
    c.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print("wrote", path)
    n_num = c["pIC50"].notna().sum()
    print(f"  {len(c)} compounds; {n_num} with a numeric pIC50, "
          f"{len(c) - n_num} qualitative (blank IC50/pIC50/class)")
    print(f"  class balance over the {n_num} scored: "
          f"{(c['Activity_class'] == 'active').sum()} active, "
          f"{(c['Activity_class'] == 'inactive').sum()} inactive "
          f"(threshold pIC50 >= {ACTIVE_PIC50})")
    print(f"  pIC50 range {c['pIC50'].min():.2f} to {c['pIC50'].max():.2f}")


if __name__ == "__main__":
    main()
