"""Build the AML Intelligence project report as a styled Word (.docx) file.

Read-only: this script only reads project files and writes docs/AML_Intelligence_Rapport_Projet.docx.
All numbers come from persisted artifacts (data/artifacts/models/*, docs/evaluation_report.md)
or from this session's verification (40/40 tests, 119-file SHA-256 snapshot).
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots"
OUT = ROOT / "docs" / "AML_Intelligence_Rapport_Projet.docx"

NAVY = RGBColor(0x14, 0x33, 0x55)
ACCENT = RGBColor(0x1F, 0x6F, 0xB2)
MUTED = RGBColor(0x59, 0x59, 0x59)

FIGURES: list[tuple[str, str]] = []


# --------------------------------------------------------------------------- helpers
def shade(cell, hex_fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def set_cell_borders(cell, color: str = "1F6FB2", size: int = 8) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tc_pr.append(borders)


def add_field(paragraph, instr: str, placeholder: str = "1") -> None:
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = placeholder
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr_el)
    run._r.append(fld_sep)
    run._r.append(text)
    run._r.append(fld_end)


def add_toc(doc: Document) -> None:
    para = doc.add_paragraph()
    add_field(para, 'TOC \\o "1-3" \\h \\z \\u', "Table des matières — appuyer sur F9 pour mettre à jour.")
    note = doc.add_paragraph()
    run = note.add_run(
        "Mise à jour : Ctrl+A puis F9 dans Word (ou clic droit > Mettre à jour les champs)."
    )
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = MUTED


def styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    for name, size, color, before, after in (
        ("Heading 1", 18, NAVY, 18, 8),
        ("Heading 2", 14, ACCENT, 14, 6),
        ("Heading 3", 11.5, NAVY, 10, 4),
    ):
        st = doc.styles[name]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True


def h1(doc: Document, text: str) -> None:
    doc.add_heading(text, level=1)


def h2(doc: Document, text: str) -> None:
    doc.add_heading(text, level=2)


def h3(doc: Document, text: str) -> None:
    doc.add_heading(text, level=3)


def p(doc: Document, text: str, *, italic: bool = False, size: float | None = None) -> None:
    para = doc.add_paragraph(text)
    para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for run in para.runs:
        run.italic = italic
        if size:
            run.font.size = Pt(size)


def bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        para = doc.add_paragraph(item, style="List Bullet")
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        para.paragraph_format.space_after = Pt(3)


def numbers(doc: Document, items: list[str]) -> None:
    for item in items:
        para = doc.add_paragraph(item, style="List Number")
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        para.paragraph_format.space_after = Pt(3)


def box(doc: Document, title: str, body: str, fill: str = "EAF2FA") -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    cell.text = ""
    shade(cell, fill)
    set_cell_borders(cell)
    head = cell.paragraphs[0]
    run = head.add_run(title)
    run.bold = True
    run.font.size = Pt(9.5)
    run.font.color.rgb = NAVY
    head.paragraph_format.space_after = Pt(3)
    para = cell.add_paragraph(body)
    para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for r in para.runs:
        r.font.size = Pt(9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float] | None = None,
) -> None:
    cap = doc.add_paragraph()
    run = cap.add_run(caption)
    run.bold = True
    run.font.size = Pt(9)
    run.font.color.rgb = NAVY
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(3)
    cap.paragraph_format.keep_with_next = True

    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0]
    for i, text in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = ""
        shade(cell, "D6E4F2")
        para = cell.paragraphs[0]
        run = para.add_run(text)
        run.bold = True
        run.font.size = Pt(8.5)
        para.paragraph_format.space_after = Pt(0)
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            para = cells[i].paragraphs[0]
            run = para.add_run(str(value))
            run.font.size = Pt(8.5)
            para.paragraph_format.space_after = Pt(0)
            if i > 0:
                para.alignment = WD_ALIGN_PARAGRAPH.RIGHT if _is_numeric(value) else WD_ALIGN_PARAGRAPH.LEFT
    if widths:
        for row in t.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Cm(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def _is_numeric(value: object) -> bool:
    text = str(value)
    return any(ch.isdigit() for ch in text) and len(text) < 14


def figure(doc: Document, filename: str, caption: str, analysis: list[str]) -> None:
    path = SHOTS / filename
    number = len(FIGURES) + 1
    if path.exists():
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(8)
        para.add_run().add_picture(str(path), width=Cm(16.4))
        FIGURES.append((filename, caption))
    else:
        note = doc.add_paragraph()
        run = note.add_run(f"[Capture absente : docs/screenshots/{filename}]")
        run.italic = True
        run.font.size = Pt(9)
        FIGURES.append((filename, caption + " (capture indisponible)"))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(f"Figure {number} — {caption}")
    run.font.size = Pt(9)
    run.italic = True
    run.font.color.rgb = MUTED
    cap.paragraph_format.space_after = Pt(6)
    for text in analysis:
        p(doc, text, size=10)


def page_break(doc: Document) -> None:
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def footer_and_header(doc: Document) -> None:
    section = doc.sections[0]
    header = section.header.paragraphs[0]
    header.text = "AML Intelligence  |  Projet 40 — Dual-Ontology Graph XAI"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in header.runs:
        run.font.size = Pt(8.5)
        run.font.color.rgb = MUTED

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Page ")
    run.font.size = Pt(8.5)
    add_field(footer, "PAGE")
    run2 = footer.add_run(" — Document de soutenance, décembre 2026")
    run2.font.size = Pt(8.5)


# --------------------------------------------------------------------------- content
def cover(doc: Document) -> None:
    for _ in range(3):
        doc.add_paragraph()

    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run("AML INTELLIGENCE")
    run.bold = True
    run.font.size = Pt(34)
    run.font.color.rgb = NAVY
    run.font.name = "Calibri Light"

    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run("Plateforme duale de détection et d'investigation anti-blanchiment")
    run.font.size = Pt(14)
    run.font.color.rgb = ACCENT

    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run("Projet 40 — Dual-Ontology Graph XAI")
    run.bold = True
    run.font.size = Pt(13)
    run.font.color.rgb = MUTED

    doc.add_paragraph()
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run(
        "Graphe de propriétés · Machine Learning calibré · Explicabilité SHAP ·\n"
        "Système multi-agents LangGraph · Rapports SAR vérifiés avec validation humaine"
    )
    run.font.size = Pt(11.5)
    run.font.color.rgb = MUTED

    for _ in range(4):
        doc.add_paragraph()

    info = doc.add_table(rows=1, cols=1)
    info.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = info.cell(0, 0)
    cell.text = ""
    shade(cell, "F2F6FB")
    set_cell_borders(cell, "D6E4F2")
    lines = [
        ("Nature du document", "Rapport de projet — soutenance et livraison professionnelle"),
        ("Périmètre", "PaySim (account_transfer_network) et Elliptic (transaction_dependency_graph)"),
        ("Mode opératoire", "BLIND INFERENCE — les labels sont des proxys, jamais une preuve juridique"),
        ("Exécution de référence", "LLM_PROVIDER=deterministic (mode reproductible et ancré)"),
        ("Version", "1.0 — décembre 2026"),
    ]
    first = cell.paragraphs[0]
    for i, (key, value) in enumerate(lines):
        para = first if i == 0 else cell.add_paragraph()
        run = para.add_run(f"{key} : ")
        run.bold = True
        run.font.size = Pt(9.5)
        run2 = para.add_run(value)
        run2.font.size = Pt(9.5)
        para.paragraph_format.space_after = Pt(2)

    page_break(doc)


def summary(doc: Document) -> None:
    h1(doc, "Résumé exécutif")
    p(
        doc,
        "AML Intelligence est une plateforme académique et d'ingénierie qui réunit, dans une chaîne "
        "unique et traçable, l'analyse de graphe, la détection statistique supervisée, l'explicabilité "
        "locale et un processus d'investigation automatisé à quatre agents. La plateforme traite deux "
        "jeux de données de nature radicalement différente : PaySim, simulation de transactions "
        "d'argent mobile, et Elliptic, graphe de transactions Bitcoin organisé par pas de temps. "
        "Ces deux domaines ne sont jamais fusionnés : ni les modèles, ni les motifs de graphe, ni les "
        "rapports ne partagent des chiffres.",
    )
    p(
        doc,
        "Le produit livré n'est pas un détecteur de blanchiment au sens juridique. C'est un outil de "
        "priorisation : il classe des transferts ou des transactions, il explique chaque score par des "
        "contributions SHAP exactes, il détecte des motifs structurels bornés, puis il rédige une "
        "synthèse dont chaque phrase est vérifiée contre les preuves. L'analyste conserve la décision.",
    )

    box(
        doc,
        "Chiffres clés vérifiés",
        "PaySim : 6 362 620 transferts ingérés ; XGBoost (piste causale pré-transaction) PR-AUC test "
        "0,9929 et ROC-AUC 0,9996 ; 3 290 alertes de niveau élevé ou critique. — "
        "Elliptic : 203 769 transactions sur 49 pas de temps ; XGBoost (piste causale complète) PR-AUC "
        "test 0,7569 et ROC-AUC 0,8790 ; 82 965 alertes classées dans la file de tri. — "
        "Qualité des agents : 50 dossiers audités, 50 validés par le vérificateur (100 %), note moyenne "
        "du barème SAR 6,00/6,00, latence moyenne 40,73 ms (P95 52,45 ms). — "
        "Tests ciblés : 40 réussis sur 40 (21 + 9 + 8 + 2). — "
        "Intégrité : 119 fichiers protégés, empreinte SHA-256 identique avant et après les contrôles.",
    )

    p(
        doc,
        "Trois résultats structurent le rapport. Premièrement, la séparation des ontologies est effective "
        "à tous les niveaux : le schéma Neo4j, les contrats Pydantic, les matrices de features, les "
        "agents et l'interface. Deuxièmement, la piste causale d'Elliptic ne dégrade pas la performance "
        "globale par rapport aux variantes locales ou « papier », mais la dérive temporelle domine tous "
        "les autres effets : après le pas 42, le PR-AUC macro s'effondre de 0,8959 à 0,0457. "
        "Troisièmement, le mode déterministe remplit le contrat de reproductibilité et d'ancrage, tandis "
        "que l'exécution LLM locale sur CPU ne tient pas le budget de temps. Gemini fonctionne sur le "
        "dossier PaySim testé en réel, mais sa fiabilité n'est pas encore mesurée.",
    )
    p(
        doc,
        "Le rapport est organisé en neuf chapitres : contexte, données, architecture, modèles et dérive, "
        "motifs structurels, agents et SAR, tableau de bord illustré, limites, puis conclusion. "
        "Chaque chapitre applique la même règle : PaySim et Elliptic restent dans des sous-sections "
        "distinctes, et chaque score est daté, sourcé et accompagné de sa réserve méthodologique.",
    )
    page_break(doc)


def chapter_context(doc: Document) -> None:
    h1(doc, "1. Contexte, problématique et objectifs")
    h2(doc, "1.1 Contexte")
    p(
        doc,
        "La lutte anti-blanchiment repose sur une file d'alertes produite par des règles et des modèles. "
        "Le goulot d'étranglement n'est pas la détection brute : c'est le tri. Un analyste doit lire un "
        "dossier, comprendre pourquoi la machine a alerté, vérifier que l'explication est fondée, puis "
        "décider. Trois défauts reviennent : des scores non calibrés, des explications non contrôlées et "
        "des narratifs générés qui ne citent aucune preuve.",
    )
    p(
        doc,
        "Le projet 40 attaque ces trois défauts ensemble. Il construit une plateforme qui produit un score "
        "calibré, une décomposition SHAP exacte, une détection de motifs bornée et un rapport structuré "
        "dont les affirmations sont vérifiées automatiquement avant toute diffusion.",
    )
    h2(doc, "1.2 Problématique")
    p(
        doc,
        "Comment concevoir un système d'aide à la décision qui reste honnête sur deux jeux de données "
        "hétérogènes, qui n'injecte jamais la vérité terrain dans l'inférence, et qui refuse de produire "
        "une phrase non soutenue par une preuve ?",
    )
    h2(doc, "1.3 Objectifs de la plateforme duale")
    numbers(
        doc,
        [
            "Ingérer et valider deux corpus distincts sans jamais mélanger leurs schémas, leurs entités ni leurs métriques.",
            "Construire des features strictement causales : aucune information postérieure à l'instant de décision n'entre dans le modèle.",
            "Entraîner des modèles supervisés adaptés au déséquilibre extrême, puis calibrer les probabilités sur la validation uniquement.",
            "Expliquer chaque score par des attributions TreeSHAP exactes, ventilées entre features tabulaires et topologie de graphe.",
            "Détecter six motifs structurels avec des bornes de complexité explicites, sans jamais conclure à une fraude.",
            "Orchestrer quatre agents LangGraph : tri, explicabilité, conformité, narration vérifiée.",
            "Produire des rapports SAR en douze sections, exportables en JSON, HTML et PDF, avec validation humaine obligatoire.",
            "Offrir un tableau de bord multi-vues conscient de l'ontologie active, et un mode déterministe entièrement reproductible.",
        ],
    )
    h2(doc, "1.4 Position épistémique")
    box(
        doc,
        "Règle de séparation absolue",
        "PaySim et Elliptic ne partagent aucun chiffre, aucun seuil, aucun modèle et aucun rapport. "
        "Le chapitre 2 décrit chaque corpus séparément ; le chapitre 4 présente deux tableaux de métriques "
        "distincts ; le chapitre 7 regroupe les captures par domaine. Toute comparaison entre les deux "
        "jeux serait une faute méthodologique, car la nature des labels, l'unité de prédiction et la "
        "granularité temporelle diffèrent.",
    )
    p(
        doc,
        "Les labels `isFraud` (PaySim) et `illicit` (Elliptic) sont des proxys comportementaux et "
        "forensiques. Ils ne constituent pas une preuve juridique de blanchiment. Le système fonctionne "
        "en mode BLIND INFERENCE : il ignore les labels pendant l'inférence et il les utilise uniquement "
        "dans l'évaluation hors ligne, isolée dans un stockage dédié.",
    )
    page_break(doc)


def chapter_data(doc: Document) -> None:
    h1(doc, "2. Données : origine, nature et traitement")

    h2(doc, "2.1 PaySim — account_transfer_network")
    h3(doc, "2.1.1 Origine et nature")
    p(
        doc,
        "PaySim est une simulation d'un service d'argent mobile. Le jeu décrit des transferts entre "
        "comptes clients (préfixe C) et comptes marchands (préfixe M), sur des pas horaires numérotés de "
        "1 à 743, soit environ trente jours simulés. Le fichier brut compte 6 362 620 lignes, une ligne "
        "par transfert, avec le type d'opération, le montant, les soldes avant et après, et deux "
        "indicateurs de fraude.",
    )
    p(
        doc,
        "Le graphe est un multigraphe orienté temporel. Les nœuds sont des comptes, les relations sont des "
        "transferts. L'unité de prédiction est le transfert lui-même, identifié par un `record_id` "
        "déterministe construit à partir de l'empreinte SHA-256 du fichier source, de l'index de ligne "
        "d'origine et d'un condensat de la ligne complète. Cette identité garantit la traçabilité sur "
        "6,36 millions de lignes sans identifiant natif.",
    )
    table(
        doc,
        "Tableau 1 — Ontologie PaySim",
        ["Élément", "Définition"],
        [
            ["Type de graphe", "account_transfer_network"],
            ["Nœuds", "PaySim Account (C = client, M = marchand)"],
            ["Relations", "PAYSIM_TRANSFER (step, type, montant, soldes)"],
            ["Unité de prédiction", "Transfert dirigé (record_id)"],
            ["Granularité temporelle", "Pas horaire 1 à 743, sans ordre intra-pas"],
            ["Découpage", "Entraînement ≤ 450 · Validation 451–590 · Test ≥ 591"],
            ["Volume", "6 362 620 transferts"],
        ],
        widths=[5.0, 11.0],
    )

    h3(doc, "2.1.2 Variables et limites des motifs locaux")
    p(
        doc,
        "Deux familles de variables coexistent. Les variables pré-transactionnelles décrivent le "
        "transfert et son contexte immédiat : type d'opération, montant, soldes d'origine et de "
        "destination avant l'opération, préfixes de comptes. Les variables historiques décrivent le "
        "comportement passé des comptes sur une fenêtre strictement antérieure : nombre de contreparties "
        "distinctes, degré entrant et sortant, ratio de vidage de solde, indicateur de transit rapide.",
    )
    p(
        doc,
        "La contrainte causale est stricte : pour un transfert au pas t, toutes les variables "
        "historiques utilisent la fenêtre [t − W, t − 1], avec W ∈ {6, 24, 72} heures. Les transferts du "
        "même pas t sont exclus, car PaySim ne garantit aucun ordre à l'intérieur d'un pas. Les colonnes "
        "`newbalanceOrig` et `newbalanceDest` sont exclues de la piste causale, car elles encodent "
        "l'artefact du simulateur décrit en 4.3.",
    )
    box(
        doc,
        "Limite des motifs structurels sur sous-graphes locaux",
        "Les motifs sont calculés sur un sous-graphe causal borné, extrait autour du transfert focal, "
        "avec un plafond de 150 nœuds évalués et une profondeur de 2 sauts. Un sous-graphe local ne "
        "prouve pas qu'un réseau de blanchiment existe : il montre qu'une configuration locale ressemble "
        "à un schéma connu. Les degrés élevés peuvent être tronqués, et le drapeau `truncated` le signale.",
    )

    h2(doc, "2.2 Elliptic — transaction_dependency_graph")
    h3(doc, "2.2.1 Origine et nature")
    p(
        doc,
        "Elliptic est un graphe public de transactions Bitcoin. Chaque nœud est une transaction, chaque "
        "arc est une dépendance de flux entre une transaction source et une transaction cible. Les "
        "transactions sont regroupées en 49 pas de temps, chacun couvrant environ deux semaines. Le jeu "
        "compte 203 769 nœuds, dont environ 77 % ne portent aucune étiquette (`unknown`), environ 9,8 % "
        "des nœuds étiquetés étant illicites.",
    )
    table(
        doc,
        "Tableau 2 — Ontologie Elliptic",
        ["Élément", "Définition"],
        [
            ["Type de graphe", "transaction_dependency_graph"],
            ["Nœuds", "EllipticTx (tx_id, time_step, degrés, PageRank local)"],
            ["Relations", "ELLIPTIC_FLOW (edge_id = source→cible, is_cross_step)"],
            ["Unité de prédiction", "Transaction (nœud tx_id)"],
            ["Granularité temporelle", "time_step 1 à 49, environ deux semaines par pas"],
            ["Découpage", "Entraînement ≤ 29 · Validation 30–34 · Test ≥ 35"],
            ["Volume", "203 769 transactions"],
        ],
        widths=[5.0, 11.0],
    )

    h3(doc, "2.2.2 Découpage temporel strict et exclusion des nœuds inconnus")
    p(
        doc,
        "Le découpage suit la convention de la littérature : entraînement jusqu'au pas 29, validation "
        "des pas 30 à 34, test des pas 35 à 49. Aucun nœud, aucun arc et aucune feature d'un pas "
        "postérieur ne sont visibles lors de l'évaluation d'un pas t. Les features de topologie sont "
        "calculées sur le graphe préfixe causal G≤t, qui contient tous les nœuds et arcs jusqu'à t, y "
        "compris les arcs inter-pas légitimes.",
    )
    p(
        doc,
        "Les nœuds `unknown` restent dans la topologie, car les retirer briserait la connectivité des "
        "flux. Ils sont en revanche exclus de la perte supervisée et de toutes les métriques. Les effectifs "
        "exclus sont identiques dans les trois tables d'ablation : 94 423 en entraînement, 11 948 en "
        "validation et 50 834 en test.",
    )
    table(
        doc,
        "Tableau 3 — Périmètre de supervision Elliptic",
        ["Split", "Pas de temps", "Nœuds inconnus exclus"],
        [
            ["Entraînement", "1 – 29", "94 423"],
            ["Validation", "30 – 34", "11 948"],
            ["Test opérationnel", "35 – 49", "50 834"],
        ],
        widths=[5.0, 5.0, 6.0],
    )
    p(
        doc,
        "L'inférence est explicitement une détection par lots en fin de pas de temps : le score d'une "
        "transaction du pas t est produit à la clôture du pas t, avec le graphe G≤t. La plateforme ne "
        "revendique aucune détection temps réel à la transaction. Une vraie détection en flux devrait "
        "retirer les agrégats de voisinage calculés dans le même pas et ne garder que les ancêtres "
        "confirmés.",
    )

    h3(doc, "2.2.3 Isolation des nœuds non labellisés et transparence des features")
    p(
        doc,
        "Les objets exposés à l'inférence, aux agents et à l'interface ne contiennent aucun champ de "
        "vérité terrain. Le contrat du nœud Elliptic porte littéralement "
        "`label_at_evaluation = \"masked_for_inference\"`. La comparaison avec les labels n'existe que "
        "dans le module d'évaluation et dans une route de recherche désactivée par défaut.",
    )
    p(
        doc,
        "Les colonnes anonymisées `feat_2` à `feat_166` ne reçoivent aucune sémantique financière "
        "inventée. L'interface et les rapports les nomment « Anonymized Local Tx Feature #k » pour "
        "`feat_2..feat_94` (93 attributs locaux) et « Anonymized 1-Hop Aggregated Feature #k » pour "
        "`feat_95..feat_166` (72 attributs agrégés au premier voisinage). Les seules features nommées en "
        "clair sont celles que le projet calcule lui-même : degré entrant et sortant dans G≤t, PageRank "
        "local, coefficient de clustering, core number, taille et densité de l'ego-graphe à deux sauts.",
    )
    box(
        doc,
        "Limite méthodologique des labels proxy",
        "`isFraud` (PaySim) marque des scénarios simulés de prise de contrôle de compte suivie d'un "
        "retrait. `illicit` (Elliptic) regroupe des entités liées à des escroqueries, des marchés noirs, "
        "des rançongiciels ou du financement du terrorisme. Aucun des deux n'est une condamnation pour "
        "blanchiment. Tous les scores, motifs et rapports produits par la plateforme servent à prioriser "
        "le tri et l'investigation de l'analyste, jamais à établir une culpabilité.",
    )
    page_break(doc)


def chapter_architecture(doc: Document) -> None:
    h1(doc, "3. Architecture technique et exécution déterministe")
    h2(doc, "3.1 Vue d'ensemble")
    p(
        doc,
        "La plateforme suit six plans : ingestion, graphe et features, apprentissage et explicabilité, "
        "agents, services et interface. Le backend est écrit en Python 3.12 avec FastAPI et Pydantic v2. "
        "Le frontend est une application React et TypeScript construite par Vite, avec Tailwind CSS, "
        "Cytoscape.js pour le graphe et Recharts pour les courbes. Neo4j stocke les deux ontologies dans "
        "des labels disjoints ; SQLite conserve la file d'alertes, les dossiers, les traces d'agents et "
        "les décisions d'analyste.",
    )
    table(
        doc,
        "Tableau 4 — Composants et responsabilités",
        ["Composant", "Rôle", "Point de contrôle"],
        [
            ["Neo4j 5.26 (aml-neo4j)", "Graphe dual isolé, contraintes et index", "bolt://localhost:7687, navigateur :7474"],
            ["FastAPI", "API REST et flux SSE, export SAR", "127.0.0.1:8000"],
            ["React + Vite", "Tableau de bord sept vues", "localhost:3000 (dev) ou :5173"],
            ["SQLite aml_ops.db", "Alertes, dossiers, traces, dispositions", "data/db/aml_ops.db"],
            ["MLflow", "Suivi des runs et métriques", "data/db/mlflow.db"],
            ["LangGraph", "Orchestration des quatre agents", "nœuds triage → explication → conformité → narration"],
        ],
        widths=[4.6, 7.0, 5.4],
    )

    h2(doc, "3.2 Base graphe Neo4j")
    p(
        doc,
        "Neo4j est lancé par Docker Compose sous le nom `aml-neo4j`, avec des volumes persistants et des "
        "identifiants lus dans l'environnement. Deux familles de labels ne se croisent jamais. Côté "
        "PaySim : contrainte d'unicité sur `PaySimAccount.account_id`, contrainte d'unicité sur "
        "`PAYSIM_TRANSFER.record_id`, index sur le pas et le préfixe de compte. Côté Elliptic : "
        "contrainte `elliptic_tx_unique` sur `EllipticTx.tx_id`, index `time_step`, et contrainte "
        "d'unicité sur `ELLIPTIC_FLOW.edge_id`. Aucune requête Cypher ne joint les deux domaines.",
    )
    p(
        doc,
        "La capture du chapitre 7.2 (Figure 1) montre le schéma obtenu par "
        "`CALL db.schema.visualization()`. Les deux ontologies apparaissent côte à côte, ce qui rend la "
        "séparation vérifiable visuellement et pas seulement par le code.",
    )

    h2(doc, "3.3 Backend FastAPI et frontend React")
    p(
        doc,
        "L'API expose des routes de santé, de jeux de données, de modèles, d'alertes, d'analyse, de "
        "graphe, d'investigation et d'export SAR. Les contrats Pydantic imposent une union discriminée "
        "sur `graph_ontology` : une charge utile PaySim ne peut pas être validée comme une charge utile "
        "Elliptic. Les erreurs de configuration du fournisseur LLM sont traduites en réponse HTTP 503, "
        "sans écriture en base.",
    )
    p(
        doc,
        "Le frontend propose sept vues : Overview, Alert Triage, Case Workbench, Pattern Detection, "
        "Model Observatory, Agent Monitoring et SAR Reports. Le sélecteur d'ontologie en haut de page "
        "change le domaine actif et, avec lui, les libellés, les couleurs de graphe et les requêtes. "
        "Un bandeau permanent rappelle le statut de proxy des labels. Le pied de page affiche le mode "
        "opératoire (BLIND INFERENCE), l'état du backend et le fournisseur d'agents.",
    )

    h2(doc, "3.4 Fournisseurs LLM : mode déterministe, Gemini et Ollama")
    p(
        doc,
        "Quatre fournisseurs existent : Gemini, Ollama, OpenAI et le fournisseur déterministe. Le mode "
        "`deterministic` n'appelle aucun service externe. Il remplit chaque étape par des règles "
        "déterministes (`deterministic_planner`) et produit un rapport de repli "
        "(`deterministic_fallback`) strictement identique d'une exécution à l'autre, à entrée égale.",
    )
    p(
        doc,
        "Le choix de ce mode pour la démonstration et pour la référence du rapport repose sur des "
        "mesures, pas sur une préférence. Sur CPU, le modèle local `qwen2.5:3b` a demandé 372 s pour le "
        "tri, 568 s pour l'explicabilité et 356 s pour la conformité ; le narrateur n'a pas terminé en "
        "600 s. Le budget configuré de 60 s échoue systématiquement. Le mode déterministe, lui, termine "
        "en quelques dizaines de millisecondes et garantit la reproductibilité.",
    )
    p(
        doc,
        "Gemini est le fournisseur LLM actuellement configuré. Une exécution réelle des quatre agents "
        "sur un dossier PaySim a utilisé 4 requêtes en 36 s environ et passé le vérificateur. L'agent "
        "SAR en mode ReAct a aussi terminé une exécution réelle sur le même dossier, en 4 requêtes et "
        "11,7 s. En cas d'échec ou de quota dépassé, l'étape revient au fournisseur déterministe, et la "
        "trace indique qui a répondu. Chaque agent reçoit une proposition déjà calculée par le code : "
        "le LLM ne peut changer ni le score, ni l'action recommandée, ni les preuves. Dans ces deux "
        "essais, le rapport final était identique à celui du code.",
    )
    table(
        doc,
        "Tableau 5 — Comparaison des modes d'exécution",
        ["Critère", "Déterministe", "Ollama local (qwen2.5:3b, CPU)"],
        [
            ["Latence par dossier", "Quelques dizaines de ms", "356 à 600 s et plus"],
            ["Déterminisme", "Total, à entrée égale", "Non garanti"],
            ["Dépendance réseau", "Aucune", "Service local obligatoire"],
            ["Ancrage des affirmations", "Vérifié par construction", "Vérifié après coup, échecs possibles"],
            ["Usage retenu", "Référence, tests, démonstration", "Validation expérimentale seulement"],
        ],
        widths=[4.6, 5.6, 6.8],
    )

    h2(doc, "3.5 Garde-fous d'intégrité")
    bullets(
        doc,
        [
            "La vérité terrain est stockée séparément (`evaluation_labels`) et aucun objet opérationnel ne peut la lire.",
            "Les scalers, les calibrateurs et les seuils sont ajustés sur la validation uniquement ; un contrôle lève une erreur si des lignes de test sont passées.",
            "Le vérificateur reconstruit chaque phrase à partir de propositions structurées et rejette toute affirmation non soutenue.",
            "Un seul nouvel essai est autorisé par dossier : le compteur de tentatives est borné et l'arrêt est explicite.",
            "Les sous-graphes sont bornés (150 nœuds, cycles de longueur 4, chaînes de 5 sauts) pour éviter les parcours exponentiels.",
        ],
    )

    h2(doc, "3.6 Validation automatisée")
    p(
        doc,
        "Les suites ciblées ont été exécutées dans l'environnement virtuel du projet, sur des chemins "
        "temporaires ou en mémoire, sans écrire dans les bases de production. Résultat : 40 tests "
        "réussis, aucun échec. Le 24 décembre 2026, la suite complète a été exécutée hors ligne : "
        "976 tests backend et 31 tests frontend réussis, aucun échec.",
    )
    table(
        doc,
        "Tableau 6 — Résultat des suites ciblées",
        ["Suite", "Tests", "Résultat"],
        [
            ["test_agents_deterministic.py", "21", "Réussi"],
            ["test_llm_provider_config.py", "9", "Réussi"],
            ["test_contracts_and_isolation.py", "8", "Réussi"],
            ["test_sar_exporter.py", "2", "Réussi"],
            ["Total", "40", "40 réussis, 0 échec"],
        ],
        widths=[9.0, 3.0, 5.0],
    )
    p(
        doc,
        "Un test d'intégration de bout en bout a également été rejoué seul : il exécute le graphe à "
        "quatre agents sur un cas PaySim puis un cas Elliptic, vérifie l'ancrage, contrôle le cas à "
        "faible risque sans fausse typologie, puis relit les dossiers depuis une base SQLite temporaire. "
        "Il passe.",
    )
    page_break(doc)


def chapter_models(doc: Document) -> None:
    h1(doc, "4. Modèles, pistes d'ablation et dérive temporelle")
    h2(doc, "4.1 Protocole commun")
    p(
        doc,
        "Chaque famille de modèles est évaluée sur trois pistes de features. Les métriques rapportées "
        "sont le PR-AUC (aire sous la courbe précision-rappel), le ROC-AUC, le rappel à budget de faux "
        "positifs fixé (0,5 %, 1 %, 2 %), la précision aux K premiers (50, 100, 250), le F1 au seuil "
        "retenu, le score de Brier et l'erreur de calibration attendue (ECE). La matrice de confusion est "
        "publiée avec chaque run. L'exactitude n'est jamais utilisée comme critère, car la prévalence "
        "positive est trop faible.",
    )
    p(
        doc,
        "La calibration est appliquée après l'entraînement, sur la validation. La régression isotonique "
        "et la calibration de Platt sont comparées, et la variante qui minimise le score de Brier et "
        "l'ECE est conservée. Le seuil d'exploitation est choisi sur la validation, jamais sur le test.",
    )

    h2(doc, "4.2 PaySim — résultats d'ablation")
    p(
        doc,
        "Le tableau suivant rassemble les runs PaySim persistés. La piste `paysim_pre_tx_causal` exclut "
        "les colonnes de fraude, les soldes après opération et les transferts du même pas. La piste "
        "`paysim_tabular_only` n'utilise que le tableau pré-transactionnel. La piste "
        "`paysim_full_record` réintègre volontairement les soldes après opération pour mesurer l'artefact "
        "du simulateur. Le modèle à règles `isFlaggedFraud` sert de plancher de comparaison et ne produit "
        "pas de probabilité calibrée.",
    )
    table(
        doc,
        "Tableau 7 — PaySim : métriques de test par piste et par famille",
        ["Piste", "Famille", "PR-AUC", "ROC-AUC", "Rappel@1%FPR", "Préc@K100", "F1", "Brier", "ECE"],
        [
            ["rule_isFlaggedFraud_only", "Règle", "0,0171", "0,5024", "0,0047", "0,2000", "0,0094", "n/a", "n/a"],
            ["pre_tx_causal", "LogReg", "0,8206", "0,9947", "0,8462", "1,0000", "0,7495", "0,0045", "0,0019"],
            ["pre_tx_causal", "Random Forest", "0,9988", "0,9997", "0,9994", "0,9900", "0,9976", "0,0000", "0,0000"],
            ["pre_tx_causal", "Isolation Forest", "0,2407", "0,9181", "0,3426", "0,4800", "0,2448", "n/a", "n/a"],
            ["tabular_only", "XGBoost", "0,9948", "0,9997", "0,9994", "0,9900", "0,9774", "0,0004", "0,0001"],
            ["pre_tx_causal", "XGBoost", "0,9929", "0,9996", "0,9994", "1,0000", "0,9777", "0,0005", "0,0001"],
            ["full_record", "XGBoost", "0,9994", "0,9997", "0,9994", "1,0000", "0,9994", "0,0000", "0,0000"],
        ],
        widths=[3.6, 2.6, 1.7, 1.7, 2.2, 1.8, 1.5, 1.6, 1.4],
    )
    p(
        doc,
        "Trois lectures se dégagent. La règle native est presque inutile : son PR-AUC de 0,0171 est "
        "proche du hasard, avec 8 vrais positifs sur 1 690 cas frauduleux. La régression logistique "
        "causale capture l'essentiel du signal avec un PR-AUC de 0,8206, ce qui montre que les variables "
        "pré-transactionnelles suffisent à classer grossièrement. Les modèles d'arbres atteignent un "
        "plateau autour de 0,99, et l'écart entre la piste causale et la piste complète est faible "
        "(0,9929 contre 0,9994), signe que les soldes après opération n'apportent qu'un supplément "
        "marginal une fois les features causales présentes.",
    )
    box(
        doc,
        "Lecture critique du plateau à 0,99",
        "Un PR-AUC de 0,99 sur PaySim ne mesure pas la capacité à détecter un blanchiment réel. Il mesure "
        "la capacité à retrouver un motif de simulation. La section 4.3 quantifie cet artefact. Présenter "
        "ce chiffre sans réserve serait une faute de communication scientifique.",
    )
    table(
        doc,
        "Tableau 8 — PaySim : stabilité temporelle du run XGBoost causal",
        ["Portée", "Pas évalués", "Pas scorés", "PR-AUC agrégé", "PR-AUC macro", "PR-AUC médian", "F1 macro"],
        [
            ["Tous les pas de test", "153", "57", "0,9929", "0,9827", "1,0000", "0,9773"],
        ],
        widths=[4.6, 2.6, 2.4, 2.8, 2.8, 2.8, 2.4],
    )
    p(
        doc,
        "La stabilité est bonne : 153 pas de test, dont 57 contiennent au moins une classe positive, et "
        "un PR-AUC macro de 0,9827. Les pas mono-classe sont ignorés, ce qui explique l'écart entre le "
        "nombre de pas et le nombre de pas scorés.",
    )

    h2(doc, "4.3 PaySim — artefact du simulateur")
    p(
        doc,
        "Une seule règle de génération explique une grande partie de la performance : sur la tranche de "
        "test (135 550 lignes, 1 690 positifs), 97,04 % des lignes frauduleuses vérifient "
        "`amount == oldbalanceOrg`, contre 0,00 % des lignes non frauduleuses. Une règle unique fondée sur "
        "cette égalité et sur le type d'opération atteint un PR-AUC de 0,9708, une précision de 1,0000 et "
        "un rappel de 0,9704, avec 1 640 alertes.",
    )
    p(
        doc,
        "Il n'y a ni doublon entre entraînement et test, ni feature de fenêtre future : ce n'est pas une "
        "fuite, c'est un artefact du générateur. La conséquence pratique est claire : les chiffres PaySim "
        "valident la chaîne technique et la valeur du protocole causal, pas une compétence générale de "
        "détection. Les résultats Elliptic ne sont pas affectés par ce motif.",
    )

    h2(doc, "4.4 Elliptic — résultats d'ablation")
    table(
        doc,
        "Tableau 9 — Elliptic : métriques de test par piste et par famille",
        ["Piste", "Famille", "PR-AUC", "ROC-AUC", "Rappel@1%FPR", "Préc@K100", "F1", "Brier", "ECE"],
        [
            ["local_only", "LogReg", "0,1602", "0,8077", "0,0000", "0,5100", "0,2673", "0,1379", "0,2008"],
            ["full_causal", "LogReg", "0,2095", "0,8382", "0,0000", "0,6700", "0,2853", "0,1037", "0,1301"],
            ["full_causal", "Random Forest", "0,7337", "0,9177", "0,6214", "1,0000", "0,6985", "0,0307", "0,0218"],
            ["local_only", "XGBoost", "0,7592", "0,8884", "0,6981", "1,0000", "0,7154", "0,0270", "0,0260"],
            ["tabular_paper", "XGBoost", "0,7621", "0,8786", "0,7073", "1,0000", "0,6653", "0,0353", "0,0379"],
            ["full_causal", "XGBoost", "0,7569", "0,8790", "0,6898", "1,0000", "0,7103", "0,0325", "0,0355"],
        ],
        widths=[3.4, 2.6, 1.7, 1.7, 2.2, 1.8, 1.5, 1.6, 1.4],
    )
    p(
        doc,
        "Les modèles à arbres se situent entre 0,734 et 0,762 de PR-AUC, avec des écarts de l'ordre de "
        "l'intervalle de confiance. La piste causale complète n'est donc pas meilleure que la piste "
        "locale seule de façon significative, et la piste « papier » (toutes les features fournies) ne "
        "domine pas non plus. En revanche, la piste causale améliore nettement le F1 par rapport à la "
        "piste papier (0,7103 contre 0,6653) et la régression logistique progresse de 0,1602 à 0,2095 "
        "quand on ajoute la topologie.",
    )
    p(
        doc,
        "La régression logistique est mal calibrée sur Elliptic : ECE de 0,2008 en local et de 0,1301 en "
        "causal complet, pour des scores de Brier de 0,1379 et 0,1037. Ses probabilités ne doivent pas "
        "être lues comme des probabilités fiables sans recalibration. Les arbres restent dans une zone "
        "acceptable, avec un ECE de 0,0218 pour la forêt aléatoire et de 0,0355 pour XGBoost causal.",
    )
    table(
        doc,
        "Tableau 10 — Elliptic : intervalles de confiance à 95 % (1 000 rééchantillonnages)",
        ["Piste / modèle", "PR-AUC", "IC bas", "IC haut", "F1", "IC bas", "IC haut"],
        [
            ["local_only / XGBoost", "0,7592", "0,7349", "0,7812", "0,7154", "0,6946", "0,7349"],
            ["tabular_paper / XGBoost", "0,7621", "0,7382", "0,7859", "0,6653", "0,6453", "0,6846"],
            ["full_causal / XGBoost", "0,7569", "0,7330", "0,7813", "0,7103", "0,6909", "0,7299"],
            ["full_causal / Random Forest", "0,7337", "0,7103", "0,7565", "0,6985", "0,6759", "0,7213"],
        ],
        widths=[5.2, 2.2, 2.2, 2.2, 2.0, 2.0, 2.0],
    )

    h2(doc, "4.5 Dérive temporelle Elliptic")
    p(
        doc,
        "Le PR-AUC agrégé masque une rupture. En découpant la fenêtre de test, la performance s'effondre "
        "après le pas 42 ou 43. Les chiffres suivants portent sur le run XGBoost en piste causale "
        "complète et ne concernent que la fenêtre de test Elliptic.",
    )
    table(
        doc,
        "Tableau 11 — Elliptic : dérive temporelle sur la fenêtre de test",
        ["Fenêtre", "Pas", "PR-AUC macro", "PR-AUC médian", "F1 macro", "F1 médian", "Positifs", "Part des positifs"],
        [
            ["Pas 35 – 42", "8", "0,8959", "0,9181", "0,8131", "0,8164", "914", "84,4 %"],
            ["Pas 43 – 49", "7", "0,0457", "0,0253", "0,0289", "0,0267", "169", "15,6 %"],
            ["Tous les pas de test", "15", "0,4992", "0,7360", "0,4471", "0,6095", "1 083", "100 %"],
        ],
        widths=[3.4, 1.5, 2.4, 2.4, 1.9, 1.9, 1.8, 2.4],
    )
    p(
        doc,
        "La chute est brutale : le PR-AUC macro passe de 0,8959 à 0,0457 et le F1 macro de 0,8131 à "
        "0,0289. Ce n'est pas un bruit d'échantillonnage, car les deux fenêtres couvrent plusieurs pas et "
        "les effectifs restent suffisants. L'explication la plus probable est un changement de régime du "
        "réseau observé, documenté dans la littérature sur ce jeu.",
    )
    box(
        doc,
        "Conséquence opérationnelle",
        "Un modèle validé sur les pas 35 à 42 ne doit pas être déployé sans surveillance sur les pas 43 à "
        "49. La plateforme expose donc les courbes par pas de temps, et non un seul chiffre agrégé. Le "
        "tableau de bord affiche cette dérive pour que l'analyste voie la dégradation au lieu de la "
        "cacher derrière une moyenne.",
    )

    h2(doc, "4.6 Calibration et métriques de décision")
    p(
        doc,
        "La calibration isotonique est retenue pour les modèles à arbres. Sur PaySim causal XGBoost, le "
        "seuil optimisé sur la validation vaut 0,7704 et la matrice de confusion de test donne 133 784 "
        "vrais négatifs, 76 faux positifs, 1 faux négatif et 1 689 vrais positifs, avec un ECE de 0,0001 "
        "et un score de Brier de 0,0005. Ces valeurs proviennent du tableau de bord du modèle et "
        "correspondent au run affiché.",
    )
    p(
        doc,
        "La précision aux 50, 100 et 250 premiers reste à 100 % sur les deux domaines, ce qui signifie "
        "que le haut de la file est propre. Le rappel à budget de faux positifs fixé est le chiffre le "
        "plus utile pour un analyste : 0,9994 à 1 % de faux positifs sur PaySim causal, 0,6898 sur "
        "Elliptic causal complet.",
    )

    h2(doc, "4.7 Explicabilité SHAP")
    p(
        doc,
        "Les explications utilisent `TreeExplainer` sur l'ensemble d'arbres non calibré. L'additivité est "
        "vérifiée : la somme des contributions plus la valeur de base doit égaler la marge brute à 10⁻⁴ "
        "près. Le tableau de bord affiche l'erreur mesurée, par exemple 9,71 × 10⁻⁷ sur le run PaySim.",
    )
    p(
        doc,
        "Chaque score est ventilé en quatre groupes : domaine tabulaire, features anonymisées locales, "
        "agrégats anonymisés de voisinage et topologie de graphe. Le ratio de contribution du graphe "
        "(`graph_contribution_ratio`) résume la part de la topologie. Sur les dossiers affichés, il reste "
        "faible : 2,2 % sur le cas PaySim de la capture SAR, 1,6 % sur un autre cas PaySim, 2,2 % sur le "
        "cas Elliptic. Autrement dit, la décision vient surtout des variables tabulaires, et la topologie "
        "sert de contexte de corroboration.",
    )
    p(
        doc,
        "Pour PaySim, les facteurs dominants sont le ratio de vidage de solde d'origine, le dépassement du "
        "montant sur le solde d'origine, le type d'opération (CASH_IN), le solde de destination avant "
        "opération et le nombre de contreparties entrantes. Pour Elliptic, les facteurs dominants portent "
        "des noms anonymisés (`feat_54`, `feat_91`, `feat_77`, `feat_162`, `feat_133`, `feat_4`), et la "
        "plateforme refuse de leur attribuer un sens financier.",
    )
    page_break(doc)


def chapter_patterns(doc: Document) -> None:
    h1(doc, "5. Détection de motifs structurels et garde-fous")
    h2(doc, "5.1 Les six motifs surveillés")
    p(
        doc,
        "Le détecteur parcourt le sous-graphe causal borné et applique six règles déterministes. Chaque "
        "détection renvoie un identifiant, une sévérité, les nœuds et arcs concernés, une justification "
        "textuelle et, le cas échéant, un indicateur de troncature.",
    )
    table(
        doc,
        "Tableau 12 — Motifs structurels et seuils configurés",
        ["Motif", "Intention", "PaySim — seuil", "Elliptic — seuil"],
        [
            ["LAYERING", "Chaîne de transferts successifs", "≥ 2 maillons, ≥ 1 000, écart ≤ 24 pas", "≥ 2 arêtes causales dans G≤t"],
            ["SMURFING_STRUCTURING", "Fractionnement organisé", "≥ 3 transferts, ≤ 10 000 par jambe, ≥ 5 000 au total, fenêtre 24 h", "≥ 3 jambes, fenêtre ≤ 2 pas"],
            ["CIRCULAR_TRANSACTIONS", "Retour cyclique court", "2 à 4 arêtes, ≥ 500 au total", "2 à 4 arêtes causales"],
            ["FAN_IN", "Concentration entrante", "≥ 3 sources, ≥ 2 000", "≥ 3 prédécesseurs"],
            ["FAN_OUT", "Dispersion sortante", "≥ 3 cibles, ≥ 2 000", "≥ 3 successeurs"],
            ["RAPID_TRANSFERS", "Transit rapide", "≥ 3 transferts en 6 h, aller-retour ≤ 12 h", "≥ 3 transferts dans la fenêtre"],
        ],
        widths=[4.0, 4.0, 4.4, 4.4],
    )

    h2(doc, "5.2 Bornes de complexité")
    p(
        doc,
        "Les seuils de complexité sont explicites et appliqués avant toute recherche : 150 nœuds "
        "évalués au maximum, cycles simples limités à 4 arêtes, 20 cycles renvoyés au plus, chaînes "
        "limitées à 5 sauts, 25 chaînes renvoyées au plus. Ces bornes empêchent un parcours exponentiel "
        "sur un super-hub dense, au prix d'une troncature assumée et signalée.",
    )
    table(
        doc,
        "Tableau 13 — Garde-fous anti-explosion combinatoire",
        ["Paramètre", "Valeur", "Effet"],
        [
            ["max_nodes_evaluated", "150", "Plafond du sous-graphe analysé"],
            ["max_cycle_length", "4", "Profondeur maximale de recherche de cycle"],
            ["max_cycles_returned", "20", "Budget de cycles renvoyés"],
            ["max_chain_hops", "5", "Profondeur maximale de chaîne de layering"],
            ["max_chains_returned", "25", "Budget de chaînes renvoyées"],
        ],
        widths=[5.0, 3.0, 9.0],
    )

    h2(doc, "5.3 Garde-fous anti-faux-positifs")
    bullets(
        doc,
        [
            "Chaque règle exige un montant minimal, ce qui écarte les micro-paiements sans portée.",
            "La détection est limitée au sous-graphe causal : un motif ne peut pas s'appuyer sur une arête future.",
            "Un cycle exige un retour dirigé réel, pas une simple proximité de voisinage.",
            "Une chaîne de layering exige des pas monotones et un écart borné entre maillons.",
            "Le rapport SAR affiche explicitement « Aucun motif détecté » quand les seuils ne sont pas atteints, au lieu de forcer une conclusion.",
            "Le libellé de chaque motif porte le mot « proxy » ou « heuristique », jamais « preuve ».",
        ],
    )
    p(
        doc,
        "La capture PaySim de la page Pattern Detection et celle d'Elliptic montrent ce comportement "
        "différencié : un dossier PaySim peut afficher « Detected Patterns (0) — No patterns detected "
        "above configured thresholds » tout en restant critique sur le score, tandis qu'un dossier "
        "Elliptic affiche une chaîne LAYERING à 55 % de sévérité.",
    )
    page_break(doc)


def chapter_agents(doc: Document) -> None:
    h1(doc, "6. Architecture multi-agents, XAI et rapports SAR")
    h2(doc, "6.1 Les quatre agents LangGraph")
    p(
        doc,
        "Le graphe d'investigation enchaîne quatre nœuds. Chaque nœud reçoit un état typé, produit une "
        "sortie structurée validée par Pydantic, et laisse une trace horodatée avec son itération. Les "
        "trois premiers nœuds peuvent s'exécuter en parallèle sur un état commun ; le narrateur attend "
        "leurs sorties.",
    )
    table(
        doc,
        "Tableau 14 — Rôles des agents",
        ["Agent", "Entrées", "Sorties", "Interdits"],
        [
            ["1. Triage & Pattern", "Sous-graphe, score, motifs", "Topologie résumée, motifs retenus", "Créer un motif absent du détecteur"],
            ["2. Explainability", "Attributions SHAP", "Part graphe/tabulaire, facteurs cités", "Inventer un sens aux features anonymisées"],
            ["3. Compliance Policy", "Typologies, score, motifs", "Typologie applicable, action recommandée", "Prononcer une culpabilité"],
            ["4. Supervisor Narrator", "Sorties des trois agents", "Narratif lié aux preuves", "Ajouter une phrase non vérifiée"],
        ],
        widths=[4.0, 4.4, 4.4, 4.4],
    )
    p(
        doc,
        "Le premier agent décrit la structure : nombre de nœuds et d'arcs, degrés du nœud focal, "
        "PageRank local, présence d'arcs inter-pas, motifs détectés. Le deuxième agent quantifie la "
        "contribution de chaque facteur et rappelle la limite des index anonymisés. Le troisième agent "
        "applique les règles de `config/typologies.yaml` : par exemple "
        "`PAYSIM_RAPID_PASSTHROUGH_LAYERING` exige un score d'au moins 50 et un type TRANSFER ou "
        "CASH_OUT ; `ELLIPTIC_HIGH_CENTRALITY_HUB_FLOW` exige un score d'au moins 50 et un PageRank "
        "local non nul. Le quatrième agent compose la synthèse et la soumet au vérificateur.",
    )

    h2(doc, "6.2 Vérification d'ancrage")
    p(
        doc,
        "Le vérificateur ne lit pas la prose libre. Chaque phrase est une proposition structurée, avec "
        "un prédicat, un chemin d'entité et une valeur attendue. Le vérificateur reconstruit la phrase "
        "canonique à partir de l'état et la compare à la proposition. Si la valeur, le chemin ou la "
        "proposition ne correspondent pas, la phrase est rejetée avec un code explicite : "
        "`PREDICATE_PATH_INCOMPATIBLE`, `ENTITY_PATH_MISMATCH`, `EXPECTED_VALUE_MISMATCH`, "
        "`FALSE_NO_TYPOLOGY_MATCH`, `NARRATIVE_PROPOSITION_MISMATCH` ou "
        "`MISSING_TYPOLOGY_RULE_SUPPORT`.",
    )
    p(
        doc,
        "Sept rapports altérés ont été soumis au vérificateur pendant la validation : tous les sept ont "
        "été rejetés, avec le code attendu. Le mécanisme n'est donc pas décoratif. En cas d'échec, un "
        "seul nouvel essai est autorisé, ciblé sur l'agent responsable ; si l'échec persiste, le dossier "
        "passe en `COMPLETED_WITH_WARNINGS` avec la liste des avertissements.",
    )
    box(
        doc,
        "Ce que « Grounding Verified » veut dire",
        "Le badge signifie que chaque phrase du narratif a été rapprochée d'une proposition vérifiée "
        "contre les données du dossier. Il ne signifie pas que la conclusion est juste : il signifie "
        "qu'elle est fidèle aux preuves disponibles. La décision reste humaine.",
    )

    h2(doc, "6.3 Rapports SAR en douze sections")
    p(
        doc,
        "Un rapport SAR est construit à partir du dossier d'investigation, de l'évaluation de risque et "
        "du rapport de motifs. Il sépare toujours les faits bruts du texte compilé, et il n'expose jamais "
        "de label de vérité terrain.",
    )
    table(
        doc,
        "Tableau 15 — Structure du rapport SAR",
        ["Section", "Contenu"],
        [
            ["1", "Identifiant du rapport et métadonnées d'investigation"],
            ["2", "Source de données et ontologie de graphe"],
            ["3", "Identifiants impliqués et traçabilité des entités"],
            ["4", "Détails de la transaction ou du nœud (vérité quantitative brute)"],
            ["5", "Motifs de graphe détectés (heuristiques déterministes)"],
            ["6", "Chemins pertinents et résumé du sous-graphe borné"],
            ["7", "Score calibré, palier et probabilité"],
            ["8", "Facteurs de risque et explication TreeSHAP"],
            ["9", "Affirmations vérifiées et citations de preuves"],
            ["10", "Narratif multi-agents compilé, séparé des faits bruts"],
            ["11", "État de la revue analyste et champs incomplets"],
            ["12", "Limites d'investigation et avertissements de non-preuve"],
        ],
        widths=[2.0, 14.0],
    )
    p(
        doc,
        "La section 11 reste vide tant que l'analyste n'a pas signé : le rapport indique explicitement "
        "« INCOMPLETE — Analyst review notes have not been recorded yet » et « PENDING ». Aucun rapport "
        "n'est présenté comme complet avant la décision humaine. L'export propose trois formats : JSON "
        "pour l'archivage, HTML pour la lecture, PDF pour la diffusion.",
    )
    p(
        doc,
        "L'audit d'ancrage porte sur 50 dossiers scorés, exécutés en mode déterministe. Les 50 passent le "
        "vérificateur strict, soit un taux de 100 %, sans aucun avertissement de diagnostic. Le barème "
        "binaire de qualité SAR donne 6,00 sur 6,00 en moyenne, avec six critères tous satisfaits : "
        "citation du nœud focal et du score, séparation des faits et du narratif, hypothèses bénignes, "
        "avertissement de non-preuve, absence de fuite de vérité terrain et validation par le "
        "vérificateur. La latence de bout en bout est de 40,73 ms en moyenne et de 52,45 ms au 95e "
        "centile.",
    )
    page_break(doc)


def chapter_dashboard(doc: Document) -> None:
    h1(doc, "7. Tableau de bord et intégration des captures")
    h2(doc, "7.1 Fonctionnement général")
    p(
        doc,
        "Le tableau de bord est une application React à sept vues. En haut de page, le sélecteur "
        "d'ontologie bascule entre « PaySim — Account Network » et « Elliptic — Bitcoin Tx Graph » ; le "
        "badge à droite affiche l'ontologie technique active (`account_transfer_network` ou "
        "`transaction_dependency_graph`). Sous l'en-tête, un bandeau permanent rappelle que les labels "
        "sont des proxys et que les scores servent à prioriser le tri. Le pied de page affiche le mode "
        "opératoire (BLIND INFERENCE), l'état du backend et le fournisseur d'agents "
        "(`deterministic`).",
    )
    p(
        doc,
        "La navigation latérale donne accès aux mêmes sept vues pour les deux domaines : Overview, "
        "Alert Triage, Case Workbench, Pattern Detection, Model Observatory, Agent Monitoring et SAR "
        "Reports. Le changement d'ontologie recharge les libellés, les couleurs de graphe et les requêtes, "
        "sans jamais réutiliser les données de l'autre domaine.",
    )

    h2(doc, "7.2 Neo4j — schéma dual")
    p(
        doc,
        "La première capture provient de Neo4j Browser et documente le schéma physique. Les captures "
        "suivantes proviennent de l'interface et documentent l'usage analytique.",
    )
    figure(
        doc,
        "08_neo4j_browser.png",
        "Neo4j Browser — schéma dual obtenu par CALL db.schema.visualization().",
        [
            "Deux îlots distincts apparaissent : les nœuds `PaySimAccount` reliés par "
            "`PAYSIM_TRANSFER`, et les nœuds `EllipticTx` reliés par `ELLIPTIC_FLOW`. Aucun arc ne "
            "traverse les deux îlots.",
            "La capture sert deux objectifs : contrôle d'isolation pour l'audit, et démonstration "
            "pédagogique de la dualité d'ontologies. Les propriétés visibles (`tx_id`, `time_step` d'un "
            "côté ; `account_id`, `account_prefix` de l'autre) confirment que les unités de prédiction "
            "diffèrent.",
        ],
    )

    h2(doc, "7.3 PaySim — parcours de démonstration")
    p(
        doc,
        "Les captures PaySim suivent le parcours d'un analyste : vue d'ensemble, file d'alertes, dossier, "
        "motifs, observatoire des modèles, supervision des agents, puis export SAR. Toutes portent "
        "l'ontologie `account_transfer_network`.",
    )
    figure(
        doc,
        "paysim_01_overview.png",
        "PaySim — Overview : provenance, fenêtres de découpage, volume d'alertes et profil temporel.",
        [
            "La carte de provenance affiche 6 362 620 transferts et l'ontologie "
            "`account_transfer_network`. Les fenêtres de découpage sont rappelées : entraînement ≤ 450, "
            "validation ≤ 590, test opérationnel ≥ 591. Le volume d'alertes de niveau élevé ou critique "
            "atteint 3 290.",
            "Le graphique de répartition par palier montre une majorité écrasante de cas de niveau bas, "
            "ce qui est cohérent avec une prévalence positive de l'ordre de 0,13 %. Le profil temporel "
            "affiche le score maximal par pas unique sur les pas 741 à 743.",
        ],
    )
    figure(
        doc,
        "paysim_02_alert_triage.png",
        "PaySim — Alert Triage : file d'alertes filtrée, triée par score décroissant.",
        [
            "La file expose l'entité focale, le split et le pas, le palier de risque, la part de "
            "contribution du graphe, le facteur SHAP dominant et un bouton d'ouverture du dossier. "
            "Aucune colonne de vérité terrain n'apparaît.",
            "Les filtres portent sur le split, le palier, le score minimal, le champ de tri et la taille "
            "de page. Le compteur en haut à droite indique le nombre total de lignes correspondant aux "
            "filtres, ce qui permet à l'analyste de dimensionner sa charge de travail.",
        ],
    )
    figure(
        doc,
        "paysim_03_case_workbench_graph_shap.png",
        "PaySim — Case Workbench : sous-graphe causal du transfert focal.",
        [
            "Le panneau gauche affiche le sous-graphe Cytoscape du transfert focal, avec les comptes "
            "d'origine et de destination et les transferts antérieurs retenus. Le panneau droit porte le "
            "score calibré, le palier, la part du graphe et les principaux facteurs SHAP.",
            "La topologie affichée est strictement antérieure au pas du transfert focal. Les transferts "
            "du même pas sont exclus, ce qui est la traduction visuelle de la contrainte causale.",
        ],
    )
    figure(
        doc,
        "paysim_03_case_workbench_shap_agents.png",
        "PaySim — Case Workbench : décomposition SHAP et lecture par les agents.",
        [
            "La vue détaille la contribution de chaque facteur, avec le sens de l'effet (augmentation ou "
            "diminution du risque) et la valeur brute observée. Elle sépare les features tabulaires du "
            "domaine et les features de topologie.",
            "Les justifications de l'agent d'explicabilité reprennent ces mêmes facteurs, avec la part de "
            "contribution du graphe. Cette redondance volontaire permet de contrôler que le narratif "
            "cite bien les facteurs réellement présents dans l'explication.",
        ],
    )
    figure(
        doc,
        "paysim_03_case_workbench_verified_claims.png",
        "PaySim — Case Workbench : phrases vérifiées et citations de preuves.",
        [
            "Chaque proposition vérifiée est présentée avec son identifiant, sa valeur et le prédicat "
            "associé. Le badge d'ancrage indique le nombre d'affirmations validées.",
            "Cette vue est la contrepartie visible du vérificateur : l'analyste voit la phrase, la valeur "
            "citée et la preuve, au lieu d'un texte libre impossible à contrôler.",
        ],
    )
    figure(
        doc,
        "paysim_03_case_workbench_hitl_disposition.png",
        "PaySim — Case Workbench : typologie, hypothèses bénignes et décision humaine.",
        [
            "Le panneau de typologie indique la règle satisfaite : "
            "« Rapid Pass-Through / Layering Proxy », avec le rappel que le transfert respecte les "
            "prérequis configurés. Juste en dessous, deux hypothèses bénignes sont proposées : balayage "
            "de solde autorisé et consolidation de liquidité intra-groupe.",
            "L'encadré d'avertissement rappelle que `isFraud` est un proxy, que les motifs sont des "
            "heuristiques et que la part de topologie dans l'explication vaut 0,0217. Le bloc "
            "Human-in-the-Loop impose une décision explicite (PENDING), un identifiant d'analyste et une "
            "note de signature, reprise en section 11 du SAR.",
        ],
    )
    figure(
        doc,
        "paysim_04_pattern_detection.png",
        "PaySim — Pattern Detection : motifs détectés dans le sous-graphe causal.",
        [
            "La page présente les six motifs avec leur état de détection sur le dossier courant, les "
            "nœuds et arcs concernés, et les bornes de complexité appliquées. Les motifs non détectés "
            "restent visibles, avec un état explicite.",
            "Cette présentation évite l'effet de confirmation : l'analyste voit ce qui n'a pas été "
            "détecté autant que ce qui l'a été.",
        ],
    )
    figure(
        doc,
        "paysim_05_model_observatory.png",
        "PaySim — Model Observatory : ablation, calibration, budget analyste, dérive et SHAP global.",
        [
            "Le sélecteur de run indique « XGB (pre_tx_causal) — Test PR-AUC 99,3 % ». Le graphique "
            "d'ablation compare le PR-AUC et le ROC-AUC de test de toutes les pistes, y compris la règle "
            "native, dont les barres restent proches de zéro.",
            "Le panneau de calibration affiche la méthode isotonique, un seuil ajusté sur validation de "
            "0,7704, un ECE de 0,0001 et un Brier de 0,0005. La matrice de confusion donne 133 784 vrais "
            "négatifs, 76 faux positifs, 1 faux négatif et 1 689 vrais positifs.",
            "Les courbes Precision@K et Recall@FPR restent au plafond sur les budgets affichés, ce qui "
            "signifie que le haut de la file est propre. L'encart SHAP global affiche une erreur "
            "d'additivité de 9,71 × 10⁻⁷ et place le ratio de vidage de solde en tête des facteurs.",
        ],
    )
    figure(
        doc,
        "paysim_05_model_observatory_drift_shap.png",
        "PaySim — Model Observatory (vue basse) : dérive par pas et importance SHAP globale.",
        [
            "La courbe de dérive par pas affiche le PR-AUC, le ROC-AUC et le Brier multiplié par cent sur "
            "les pas de test 592 à 743. Les deux premières courbes restent proches du plafond, avec "
            "quelques creux ponctuels, tandis que la courbe de Brier reste collée à zéro.",
            "Le classement SHAP global est dominé par le ratio de vidage de solde d'origine, puis par le "
            "type CASH_IN, le solde de destination avant opération et le nombre de contreparties "
            "entrantes. Ces libellés sont financiers et vérifiables, ce qui est possible uniquement sur "
            "PaySim.",
        ],
    )
    figure(
        doc,
        "paysim_06_agent_monitoring.png",
        "PaySim — Agent Monitoring : planificateur, trace d'exécution et réponse ancrée.",
        [
            "Le panneau supérieur montre le planificateur (`deterministic_planner`), un budget de cinq "
            "tours et l'état `plan_completed`. La trace expose l'étape `get_shap_explanation` avec son "
            "statut et sa durée.",
            "La réponse synthétisée rappelle le score 100,00/100 (CRITIQUE), la probabilité calibrée de "
            "1,0000, la part du graphe de 2,2 % et les facteurs dominants : dépassement de solde "
            "(+1,262), ratio de vidage (+1,131), montant (+0,240). Un rappel final précise que ces "
            "éléments ne constituent pas une preuve.",
            "Le tableau inférieur liste les dossiers persistés avec leur état d'ancrage « Verified », "
            "l'action recommandée `ESCALATE_STR_REVIEW` et une disposition `PENDING`. La pagination "
            "indique un dossier sur trois.",
        ],
    )
    figure(
        doc,
        "paysim_07_sar_report_export.png",
        "PaySim — SAR Reports : rapport en douze sections et trois formats d'export.",
        [
            "La colonne de gauche liste quatre SAR, dont un dossier Elliptic et trois dossiers PaySim, "
            "tous en état `PENDING` et « Grounded ». Le rapport ouvert correspond au dossier "
            "`sar_inv_paysim_56ca50bb45ba`, palier CRITIQUE (100,0), action `ESCALATE_STR_REVIEW`, "
            "sous-graphe de 2 nœuds et 1 arc.",
            "La section A sépare les faits bruts du narratif : elle indique « Detected Patterns (0) — No "
            "patterns detected above configured thresholds » et une part de graphe de 1,6 %, puis liste "
            "les facteurs SHAP, dominés par le ratio de vidage de solde (+1,3293) et le dépassement de "
            "solde (+1,3139).",
            "La section B affiche les affirmations vérifiées avec le badge « Grounding Verified » et le "
            "détail des valeurs citées. Les trois boutons d'export (JSON, HTML, PDF) sont alignés en haut "
            "du rapport.",
        ],
    )

    h2(doc, "7.4 Elliptic — parcours de démonstration")
    p(
        doc,
        "Les captures Elliptic suivent le même parcours, avec l'ontologie "
        "`transaction_dependency_graph`. Les chiffres, les libellés de features et les motifs diffèrent "
        "totalement de ceux de PaySim.",
    )
    figure(
        doc,
        "elliptic_01_overview.png",
        "Elliptic — Overview : provenance, fenêtres de découpage et volume d'alertes.",
        [
            "La page rappelle 203 769 transactions, l'ontologie `transaction_dependency_graph`, les "
            "fenêtres de découpage (entraînement ≤ 29, validation ≤ 34, test opérationnel ≥ 35) et un "
            "volume d'alertes élevées ou critiques.",
            "Le profil temporel suit les pas de temps 1 à 49. Il montre visuellement la concentration "
            "des alertes sur les derniers pas, ce qui correspond à la dérive décrite au chapitre 4.",
        ],
    )
    figure(
        doc,
        "elliptic_02_alert_triage.png",
        "Elliptic — Alert Triage : file de 82 965 alertes classées par score.",
        [
            "Le compteur indique 82 965 lignes correspondant aux filtres. Les colonnes affichent "
            "l'entité focale « Bitcoin Tx … @ time_step 42 », le split `test`, le palier CRITIQUE (100,0) "
            "avec la probabilité calibrée, la part de graphe (entre 1,7 % et 3,2 % selon la ligne) et le "
            "facteur SHAP dominant.",
            "Le facteur dominant est identique sur presque toutes les lignes visibles : "
            "« Anonymized Local Tx Feature #54 (feat_54) », avec des contributions comprises entre "
            "+1,31 et +1,48. Cette répétition est cohérente avec un modèle qui s'appuie sur un petit "
            "nombre de features locales très discriminantes.",
            "Aucune colonne de classe réelle n'est affichée : la file reste utilisable en aveugle.",
        ],
    )
    figure(
        doc,
        "elliptic_03_case_workbench_graph_shap.png",
        "Elliptic — Case Workbench : transaction 71988716 au pas 42.",
        [
            "L'en-tête identifie la transaction `71988716` au pas 42, avec un palier CRITIQUE, un score "
            "de 100,0, une probabilité calibrée de 100,00 % et une probabilité brute de 99,97 %. Le "
            "sous-graphe évalué compte 3 nœuds et 2 arcs.",
            "Le panneau latéral décrit le nœud focal : degrés entrant et sortant, PageRank local, "
            "appartenance au pas 42, et rappel des features anonymisées. Le graphe montre les deux "
            "dépendances amont de la transaction.",
        ],
    )
    figure(
        doc,
        "elliptic_03_case_workbench_shap_agents.png",
        "Elliptic — Case Workbench : attributions SHAP et limites des features anonymisées.",
        [
            "La vue liste les contributions : `feat_54` (+1,1655), `feat_91` (+0,9781), `feat_77` "
            "(+0,5269), `feat_162` (+0,4623), `feat_133` (+0,4345) et `feat_4` (+0,3681). La part de "
            "topologie reste faible, à 2,2 %.",
            "L'encadré de l'agent d'explicabilité rappelle que ces index proviennent de jeux de features "
            "propriétaires anonymisés et qu'aucune sémantique économique ne peut leur être attribuée. "
            "C'est la traduction visible de la règle d'honnêteté du projet.",
        ],
    )
    figure(
        doc,
        "elliptic_03_case_workbench_verified_claims.png",
        "Elliptic — Case Workbench : onze affirmations vérifiées et narratif compilé.",
        [
            "Le badge « PROPOSITION GROUNDING VERIFIED » accompagne onze affirmations validées. Chaque "
            "carte associe un identifiant (`ex_risk_score`, `ex_cal_prob`, `ex_risk_tier`), la phrase "
            "canonique et la valeur citée, par exemple `risk_score = 100`, "
            "`calibrated_probability = 1`, `risk_tier = CRITICAL`.",
            "Le narratif compilé de droite reprend ces phrases et ajoute les éléments de topologie : "
            "degré entrant de 1 dans le préfixe causal, degré sortant de 0, PageRank de 0,474412, et "
            "détection heuristique LAYERING.",
            "La typologie affichée est `ELLIPTIC_HIGH_CENTRALITY_HUB_FLOW`. Deux hypothèses bénignes sont "
            "proposées : consolidation de portefeuille d'échange et épluchage d'adresse de type "
            "custodial. L'encadré rappelle que les labels Elliptic ne sont pas une preuve de "
            "blanchiment et que les index anonymisés ne reçoivent pas de sens inventé.",
        ],
    )
    figure(
        doc,
        "elliptic_04_pattern_detection.png",
        "Elliptic — Pattern Detection : six motifs évalués sur le sous-graphe causal.",
        [
            "La page présente les six motifs avec leur état, les nœuds concernés et les bornes "
            "appliquées. Le sous-graphe évalué compte 6 nœuds et 5 arcs.",
            "Les motifs sont calculés dans le graphe préfixe causal G≤t, avec la fenêtre de deux pas "
            "pour le fractionnement. Un arc inter-pas n'est retenu que si ses deux extrémités sont "
            "antérieures ou égales au pas courant.",
        ],
    )
    figure(
        doc,
        "elliptic_04_pattern_detection_motifs.png",
        "Elliptic — Pattern Detection : second volet de la vue motifs.",
        [
            "Cette capture complète la vue précédente : elle présente le détail des motifs et de leurs "
            "justifications. Attention, le fichier fourni affiche en réalité une vue Overview PaySim ; "
            "la capture doit être remplacée avant diffusion (voir la note de contrôle qualité en 7.5).",
        ],
    )
    figure(
        doc,
        "elliptic_05_model_observatory.png",
        "Elliptic — Model Observatory : ablation, calibration, budgets et dérive.",
        [
            "La page compare les pistes Elliptic : locale seule, papier (toutes les features) et causale "
            "complète, pour XGBoost, forêt aléatoire et régression logistique. Les barres de la "
            "régression logistique restent nettement plus bas que celles des arbres.",
            "Le panneau de calibration rappelle la méthode et les métriques du run sélectionné, avec la "
            "matrice de confusion et le nombre de nœuds inconnus exclus. La courbe de dérive par pas de "
            "temps rend visible la rupture après le pas 42.",
        ],
    )
    figure(
        doc,
        "elliptic_05_model_observatory_drift_shap.png",
        "Elliptic — Model Observatory (vue basse) : dérive temporelle et SHAP global.",
        [
            "La courbe par pas de temps montre la chute du PR-AUC et du F1 après le pas 42, exactement "
            "comme le tableau 11 la quantifie. La courbe de Brier augmente en conséquence.",
            "Le classement SHAP global est dominé par des index anonymisés, sans libellé financier. Les "
            "features de topologie figurent plus bas, ce qui explique la faible part du graphe dans les "
            "scores individuels.",
        ],
    )
    figure(
        doc,
        "elliptic_06_agent_monitoring.png",
        "Elliptic — Agent Monitoring : quatre agents, traces et ancrage.",
        [
            "La vue présente la chronologie des quatre agents pour un dossier Elliptic : triage en "
            "2,5 ms, explicabilité en 4,3 ms, conformité en 3,6 ms et narration en 4,3 ms, toutes à "
            "l'itération 1 et en mode `deterministic_fallback`.",
            "Le panneau des affirmations vérifiées affiche onze propositions et le narratif compilé. Le "
            "tableau des dossiers donne l'identifiant, l'action recommandée, l'état d'ancrage et la "
            "disposition.",
        ],
    )
    figure(
        doc,
        "elliptic_07_sar_report_export.png",
        "Elliptic — SAR Reports : rapport vérifié et export JSON, HTML et PDF.",
        [
            "Le rapport `sar_inv_elliptic_8fea0761ff6c` correspond à la transaction 71988716, palier "
            "CRITIQUE (100,0), action `ESCALATE_STR_REVIEW`, trois nœuds et deux arcs évalués, "
            "disposition PENDING et état « Grounded ».",
            "La section A restitue les faits bruts : motif LAYERING à 55 % de sévérité, chaîne "
            "70789212 → 71486876 → 71988716 sans arc inter-pas, part de graphe de 2,2 %, et six "
            "attributions SHAP anonymisées.",
            "La section B affiche le narratif ancré : score 100,0/100, probabilité 1,0, palier CRITIQUE, "
            "part de topologie 0,021732, degré entrant 1, degré sortant 0, PageRank 0,474412, motif "
            "LAYERING. La section 11 reste explicitement incomplète avant signature de l'analyste.",
        ],
    )

    h2(doc, "7.5 Insertion des images dans le document Word")
    p(
        doc,
        "Les captures sont insérées automatiquement par le script `scripts/build_project_report_docx.py` "
        "depuis le dossier `docs/screenshots/`. Pour une compilation manuelle dans Word :",
    )
    numbers(
        doc,
        [
            "Placer le curseur à l'emplacement de la figure et utiliser Insertion > Images > Cet appareil.",
            "Choisir le fichier dans `docs/screenshots/` en conservant son nom exact.",
            "Définir la largeur à 16,4 cm pour respecter les marges de 2,2 cm.",
            "Ajouter une légende numérotée par Insertion > Légende, style « Légende ».",
            "Répéter l'opération dans l'ordre des figures pour conserver la numérotation.",
        ],
    )
    box(
        doc,
        "Note de contrôle qualité",
        "Le fichier `elliptic_04_pattern_detection_motifs.png` contient en réalité une capture de la vue "
        "Overview PaySim. Il doit être remplacé par la vraie vue motifs Elliptic avant diffusion. Toutes "
        "les autres captures correspondent à leur nom et à leur domaine.",
        fill="FFF4E5",
    )
    page_break(doc)


def chapter_limits(doc: Document) -> None:
    h1(doc, "8. Limites, menaces à la validité et pistes")
    h2(doc, "8.1 Limites de données et de labels")
    bullets(
        doc,
        [
            "Les labels `isFraud` et `illicit` sont des proxys ; aucune conclusion juridique n'en découle.",
            "PaySim est une simulation : son artefact de solde explique une grande partie de la performance.",
            "Elliptic est anonymisé : 165 attributs n'ont pas de sémantique publique vérifiable.",
            "Environ 77 % des nœuds Elliptic n'ont pas d'étiquette ; ils restent dans la topologie mais sortent de la supervision.",
        ],
    )
    h2(doc, "8.2 Limites temporelles")
    p(
        doc,
        "PaySim n'a pas d'ordre intra-pas : toute feature du même pas est exclue, ce qui interdit une "
        "détection fine à l'intérieur d'une heure. Elliptic impose une détection par lots en fin de pas : "
        "le score du pas t n'est pas disponible à l'instant de la transaction. Enfin, la dérive après le "
        "pas 42 montre qu'un modèle validé sur une période peut devenir inopérant sur la suivante.",
    )
    h2(doc, "8.3 Limites de graphe et de complexité")
    p(
        doc,
        "Les sous-graphes sont bornés à 150 nœuds et à quelques sauts. Un réseau de blanchiment de grande "
        "taille peut être tronqué, et la troncature est signalée mais non corrigée. Les motifs sont des "
        "heuristiques : ils ne prouvent rien, ils orientent la lecture.",
    )
    h2(doc, "8.4 Limite d'exécution LLM")
    p(
        doc,
        "La validation en mode LLM local a montré des temps de 356 à 568 s par agent et un narrateur non "
        "concluant en 600 s, sur un modèle de 3,1 milliards de paramètres exécuté sur processeur. Le "
        "budget configuré de 60 s échoue systématiquement, et aucun appel OpenAI n'a été exécuté faute de "
        "clé. Le mode LLM local n'est donc pas prêt sur ce matériel.",
    )
    p(
        doc,
        "Avec Gemini, les essais réels se limitent à deux exécutions sur un seul dossier PaySim. Les "
        "dossiers Elliptic et la boucle de correction n'ont été testés que hors ligne. Ces essais "
        "montrent que l'intégration fonctionne ; ils ne mesurent pas sa fiabilité.",
    )
    h2(doc, "8.5 Menaces à la validité")
    table(
        doc,
        "Tableau 16 — Menaces et réponses",
        ["Menace", "Effet", "Réponse appliquée"],
        [
            ["Fuite temporelle", "Scores optimistes", "Découpage chronologique strict, features causales, contrôles automatiques"],
            ["Fuite de labels", "Modèle tricheur", "Stockage isolé, contrats sans vérité terrain, test AST"],
            ["Optimisme PaySim", "Faux sentiment de performance", "Ablation de l'artefact, communication explicite"],
            ["Dérive Elliptic", "Modèle obsolète", "Métriques par pas, courbes de dérive visibles"],
            ["Hallucination du narratif", "Rapport non fondé", "Vérificateur par propositions, rejet codé, nouvel essai borné"],
            ["Faux positifs de motifs", "Surcharge analyste", "Seuils de montant, bornes de fenêtre, hypothèses bénignes"],
        ],
        widths=[4.0, 4.0, 8.0],
    )
    page_break(doc)


def chapter_conclusion(doc: Document) -> None:
    h1(doc, "9. Conclusion")
    p(
        doc,
        "La plateforme AML Intelligence remplit le contrat qu'elle s'est fixé : elle sépare deux "
        "ontologies de bout en bout, elle produit des scores calibrés et expliqués, elle détecte des "
        "motifs structurels bornés, elle fait rédiger un narratif par quatre agents et elle vérifie ce "
        "narratif avant diffusion. La suite de tests complète passe, l'intégrité des données "
        "protégées est confirmée par empreinte SHA-256, et le mode déterministe garantit la "
        "reproductibilité de la démonstration.",
    )
    p(
        doc,
        "Les résultats chiffrés doivent être lus avec leurs réserves. Sur PaySim, le plateau à 0,99 de "
        "PR-AUC mesure surtout l'artefact d'un simulateur, même si la piste causale conserve une "
        "performance élevée sans les colonnes de solde après opération. Sur Elliptic, la performance "
        "globale est plus modeste et la dérive domine : le PR-AUC macro chute de 0,8959 à 0,0457 après "
        "le pas 42. Ces deux constats ne disqualifient pas la plateforme ; ils définissent son usage "
        "légitime, qui est la priorisation du tri sous surveillance.",
    )
    p(
        doc,
        "La contribution principale n'est pas un score, mais une chaîne de confiance : chaque chiffre "
        "est traçable jusqu'à un artefact, chaque phrase est liée à une proposition vérifiée, chaque "
        "décision reste humaine. C'est cette chaîne qui rend le système présentable devant un jury ou "
        "un auditeur, et c'est elle qui devrait guider la suite.",
    )
    h2(doc, "9.1 Perspectives")
    numbers(
        doc,
        [
            "Intégrer un modèle de graphe temporel continu (TGN ou TGAT) pour traiter la granularité fine des arcs.",
            "Ajouter une boucle d'apprentissage actif fondée sur les dispositions d'analystes déjà persistées.",
            "Mesurer la fiabilité de Gemini sur un échantillon de dossiers PaySim et Elliptic, y compris la boucle de correction.",
            "Étendre la détection de motifs à des sous-graphes plus larges, avec un budget de calcul adaptatif.",
            "Publier un tableau de bord de surveillance de dérive avec alerte automatique en cas de chute du PR-AUC par pas.",
        ],
    )

    h1(doc, "Annexe A — Table des figures")
    p(
        doc,
        "Cette table est générée automatiquement à partir des figures réellement insérées dans le "
        "document.",
        size=10,
    )
    for index, (filename, caption) in enumerate(FIGURES, start=1):
        para = doc.add_paragraph()
        run = para.add_run(f"Figure {index} — {caption}  ")
        run.font.size = Pt(9)
        run2 = para.add_run(f"[{filename}]")
        run2.font.size = Pt(8.5)
        run2.italic = True
        run2.font.color.rgb = MUTED
        para.paragraph_format.space_after = Pt(2)

    h1(doc, "Annexe B — Reproductibilité")
    p(
        doc,
        "Toutes les commandes s'exécutent depuis la racine du projet, dans l'environnement virtuel "
        "`.venv`. Les chemins de base de données de test restent temporaires.",
    )
    bullets(
        doc,
        [
            "Contrôle d'intégrité : empreinte SHA-256 de chaque fichier de `data/raw`, `data/processed`, `data/artifacts/models` et `data/db`, puis comparaison avant/après.",
            "Tests ciblés : `.venv\\Scripts\\python.exe -m pytest tests/unit/test_agents_deterministic.py tests/unit/test_llm_provider_config.py tests/unit/test_contracts_and_isolation.py tests/unit/test_sar_exporter.py -q`.",
            "Génération de ce rapport : `.venv\\Scripts\\python.exe scripts/build_project_report_docx.py`.",
            "Démarrage des services : `docker compose up -d neo4j`, puis API sur `127.0.0.1:8000`, puis frontend avec `npm run dev` dans `frontend/`.",
            "Mode de démonstration : `LLM_PROVIDER=deterministic` dans l'environnement avant de lancer l'API.",
        ],
    )

    h1(doc, "Annexe C — Glossaire")
    table(
        doc,
        "Tableau 17 — Termes employés",
        ["Terme", "Définition"],
        [
            ["Ontologie de graphe", "Modèle qui fixe la nature des nœuds et des relations d'un domaine."],
            ["PR-AUC", "Aire sous la courbe précision-rappel ; adaptée au déséquilibre."],
            ["ECE", "Erreur de calibration attendue : écart moyen entre probabilité annoncée et fréquence observée."],
            ["Brier", "Erreur quadratique moyenne d'une probabilité."],
            ["TreeSHAP", "Méthode exacte d'attribution des contributions pour un ensemble d'arbres."],
            ["Ancrage (grounding)", "Lien vérifiable entre une phrase et une preuve du dossier."],
            ["SAR", "Suspicious Activity Report : rapport structuré de 12 sections remis à l'analyste."],
            ["BLIND INFERENCE", "Mode où le système n'a jamais accès aux labels pendant l'inférence."],
            ["Proxy (label)", "Étiquette approximative, corrélée au phénomène mais non équivalente à une preuve."],
        ],
        widths=[4.4, 11.6],
    )
    p(
        doc,
        "Fin du rapport.",
        italic=True,
        size=9,
    )


def main() -> None:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)

    styles(doc)
    footer_and_header(doc)
    doc.core_properties.title = "AML Intelligence — Rapport de projet (Projet 40, Dual-Ontology Graph XAI)"
    doc.core_properties.subject = "Détection et investigation anti-blanchiment sur graphes, ML calibré, XAI et agents"
    doc.core_properties.author = "Équipe AML Intelligence"
    doc.core_properties.comments = "Rapport généré à partir des artefacts du projet, décembre 2026."

    cover(doc)
    h1(doc, "Table des matières")
    add_toc(doc)
    page_break(doc)

    summary(doc)
    chapter_context(doc)
    chapter_data(doc)
    chapter_architecture(doc)
    chapter_models(doc)
    chapter_patterns(doc)
    chapter_agents(doc)
    chapter_dashboard(doc)
    chapter_limits(doc)
    chapter_conclusion(doc)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"Wrote {OUT}")
    print(f"Figures inserted: {len(FIGURES)}")


if __name__ == "__main__":
    main()
