"""
Field mapping configuration for extraction types and aliases.

This module defines two types of field extraction:
1. KEY-VALUE: Extract actual values (company names, dates, numbers, etc.)
2. PRESENCE: Detect if a field/service exists (YES/NO)
"""

# KEY-VALUE FIELDS: Extract actual values from the document
KEY_VALUE_FIELDS_MAPPING = {
    "Raison Sociale": ["La Société(Client Name)"],
    "Code Postal": ["Siège Social - 5 digits(Postal Code)"],
    "Ville": ["Siège Social - after the 5 digits(City)"],
    "Effectif CONTRAT": ["Nombre de salariés traités mensuellement en paie(Number of employees)"],
    "Nombre de sociétés": ["NOMBRE D'ENTITE(S) JURIDIQUE(S)(number of societies/companies)"],
    "Nombre d'établissements": ["Nombre d'Etablissement(s)(number of establishments; if the number is not mentionned, we have a list with the establishments, count the list items)"],
    "Nombre de conventions collectives suivies par le modèle": ["CONVENTION(S) COLLECTIVE(S) (CODE IDCC) : (followed by ADP)"],
    "Nombre de conventions collectives non suivies par le modèle": ["CONVENTION(S) COLLECTIVE(S) (CODE IDCC) : (not followed by ADP)"],
    "Modèle de service PAIE": ["1.3 Périmètre de Services -> Domaine -PAIE ->Service - Administration du personnel, paie et déclaratif -> Prestation retenue (if  'Managed Services' ->return 'MS'; 'Coproduction avancée' ->return 'CPA'; 'Coproduction' ->return 'PROC'; if 'Streamline' ->return 'Streamline'; if 'Celergo'  -> return 'Celergo'"],
    "Modèle de service RH": ["Essentiel/ Premium/ Sans module RH (If the 'modele de service rh' does appear on the contract; if not, default to 'premium')"],
    "Date signature du contrat": ["Date (Contrat signature date)"],
    "N° de Contrat": ["Contrat N°FY (Contract number - the info after: Contrat N°)"]
}

# PRESENCE FIELDS: Detect if field exists in document (YES/NO)
PRESENCE_FIELDS_MAPPING = {
    "Paie": [
        "Domaine: Paie -> Administration du personnel, paie et déclaratif"
    ],
    "IJ service": [
        "Domaine: Paie -> IJ service"
    ],
    "Epargne salariale": [
        "Domaine: Paie -> Epargne salariale"
    ],
    "Gestion des engagements": [
        "Domaine: Paie -> Gestion des engagements"
    ],
    "Tickets restaurant": [
        "Domaine: Paie -> Tickets restaurant"
    ],
    "Logo": [
        "Domaine: Paie -> Logo / logo en couleur"
    ],
    "ACE COMPLET (Assistant Contrôle Expert)": [
        "Domaine: Paie -> ACE COMPLET (Assistant Contrôle Expert)/ ACE"
    ],
    "Ligne sociale": [
        "Domaine: Paie -> Ligne sociale"
    ],
    "IDD (indemnité de départ)": [
        "Domaine: Paie -> IDD - Indemnités De Départ"
    ],
    "Interface PAIE sortante compta, intéressement, PEE, ...": [],
    "Dérogation Multipériode Emploi pour DPME": [
        "Dérogation Multipériode Emploi pour DPME / MPE / Multi-période d'emploi (MPE)"
    ],
    "Rétroactivité": [
        "Domaine: Paie -> Rétroactivité"
    ],
    "Bulletins affranchis (si refus dématérialisation)": [
        "Bulletins affranchis (si refus dématérialisation) / Envoi des bulletins au domicile/ Bulletins affranchis"
    ],
    "GTA EXTERNE : interface GTA en entrée": [],
    "Processus Coll admin seul DPME ONE": [
        "For PME WEB clients: if in the \"N° de Contrat\" we find ONE  &  if \"collaboratif administratif\" (and it's the only collaboratif present) found on 1.3 Périmètre de Services or 2. CONDITIONS FINANCIERES"
    ],
    "Processus Coll admin seul DPME WEB": [
        "For PME WEB clients: if in the \"N° de Contrat\" we find PME (without ONE) & if \"collaboratif administratif\" (and it's the only collaboratif present) found on 1.3 Périmètre de Services or 2. CONDITIONS FINANCIERES"
    ],
    "Processus coll admin + absence + Arbre contexte T1": [
        "if multiple \"collaboratif \" appear & without GTA domaine (\"Gestion Absences / Temps / Activités)\")"
],
    "Reprise signalétique avec historiques(données dossier salariés  sur thèmes validés ADP(spécifique DGE*)": [
        "If \"Reprise historiques\" without BVRH found on the contract"
    ],
    "Onboarding (prérequis Processus coll admin et absence si DPMEW)": [
        "if \"Onboarding\" found"
    ],
    "Création requête(s) spécifique(s) BO": [
        "\"Requêteur BO\" / \"Requête BO\""
    ],
    "Processus contrat sans E Signature": [
        "if 'Processus contrat' or 'Contrat'/'contrats'   without 'E-signature' found on the contract"
    ],
    "Processus contrat avec E Signature": [
        "if 'Processus contrat' or 'Contrat'/'contrats'   with 'E-signature' found on the contract"
    ],
    "Interface GAP entrante (embauche, mise à jour dossier …)": [],
    "Interface GAP sortante : GTA, RH": [],
    "ADPC (ADP Connection)": [
        "ADPC (ADP Connection) / ADP Connection / ADPC"
    ],
    "SFTP (Service de transfert de fichiers sécurisé par SSH)": [
        "SFTP (Service de transfert de fichiers sécurisé par SSH) / SFTP"
    ],
    "SSO (Service d'authentification de session)": [
        "SSO (Service d'authentification de session) / SSO"
    ],
    "GT ADP sans gestion des activités (T3)": [],
    "GT ADP avec gestion des activités (option 4 du descriptif GTA)": [
        "if \"option 4\" found on the contract"
    ],
    "Processus coll admin + absence + Arbre contexte T3": [
        "if multiple \"collaboratif \" appear & with GTA domaine (\"Gestion Absences / Temps / Activités)\")"
    ],
    "Badgeuses": [
        "Badgeuses"
    ],
    "Coffre fort employeur": [
        "Coffre-fort employeur"
    ],
    "Reprise de l'historique BVRH": [
        "Reprise de l'historique BVRH/ BVRH/ Bure@u Virtuel RH / Bureau Virtuel RH"
    ],
    "Coffre fort salarié": [
        "Coffre-fort employé « e-distribution » / Coffre fort salarié / E-Distribution"
    ],
    "Espace Gestion de Documents (GED)": [
        "Espace Gestion de Documents"
    ],
    "Base de Données Economiques et Sociales seul (sans Pilotage RH)": [
        "Coffre-fort BDES / Base de Données Economiques et Sociales/ BDES- without Pilotage RH"
    ],
    "E-signature": [
        "E-signature('IMPORTANT: Only check for 'E-signature' inside tables. Ignore matches in the Client signature section or outside tables.')"
    ],
    "Pilotage RH sans BDESE": [
        "Pilotage RH without Coffre-fort BDES / Base de Données Economiques et Sociales / BDES"
    ],
    "Pilotage RH avec BDESE": [
        "Pilotage RH with Coffre-fort BDES / Base de Données Economiques et Sociales / BDES"
    ],
    "Entretiens": [
        "Entretiens / Entretiens & Compétences"
    ],
    "Formation": [
        "Formation"
    ],
    "Revue des talents": [
        "Revue des Talents"
    ],
    "Pilotage Masse Salariale": [
        "Pilotage de la Masse Salariale"
    ],
    "Revue des Rémunérations": [
        "Revue des Rémunérations"
    ],
    "Bilan Social Individualisé": [
        "Bilan Social Individualisé"
    ],
    "Baromètre RH": [
        "Baromètre RH"
    ],
    "ADP Compensation Benchmark": [
        "Benchmark / ADP Compensation Benchmark"
    ]
}



def get_extraction_type(field_Name: str) -> str:
    """
    Determine extraction type for a field.
    
    Args:
        field_Name: The field name to check

    Returns:
        "KEY-VALUE" or "PRESENCE"
    """
    if field_Name in KEY_VALUE_FIELDS_MAPPING:
        return "KEY-VALUE"
    elif field_Name in PRESENCE_FIELDS_MAPPING:
        return "PRESENCE"
    else:
        return "KEY-VALUE"  # Default to KEY-VALUE


def get_aliases(field_Name: str) -> list:
    """
    Get aliases for a field.
    Args:
        field_Name: The field name to look up

    Returns:
        List of alias strings
    """
    if field_Name in KEY_VALUE_FIELDS_MAPPING:
        return KEY_VALUE_FIELDS_MAPPING[field_Name]
    elif field_Name in PRESENCE_FIELDS_MAPPING:
        return PRESENCE_FIELDS_MAPPING[field_Name]
    else:
        return []
