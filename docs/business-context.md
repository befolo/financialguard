# Contexte metier — FinancialGuard

> Ce document motive le choix du sujet par des faits publics sourcés. Il ne
> decrit ni les systemes, ni les donnees, ni les decisions reelles d'aucune
> banque.

## Pourquoi la fraude mobile money ?

- L'Afrique subsaharienne a construit le plus grand ecosysteme de mobile
  money au monde : environ **1,1 milliard de comptes enregistres** traitant
  **1,1 trillion $ de transactions par an** en 2025.
  Source : [GSMA — State of the Industry Report on Mobile Money 2025](https://www.gsma.com/sotir/)
- Cette croissance s'accompagne d'une fraude importante : environ
  **4 milliards $ sont detournes chaque annee** du systeme mobile money
  africain.
- Repartition typique des typologies de fraude : le **SIM swap represente
  environ 43%** de la fraude mobile money, la **fraude assistee par agent
  environ 38%**. En 2025, la fraude d'identite a touche 90% des operateurs
  et l'ingenierie sociale 88%.
  Source : [GSMA — Mobile Money Fraud Typologies and Mitigation Strategies (2024)](https://www.gsma.com/solutions-and-impact/connectivity-for-good/mobile-for-development/wp-content/uploads/2024/05/Mobile-Money-Fraud-Typologies-and-Mitigation-Strategies-20.05.24.pdf)

## Lien avec le secteur bancaire camerounais

Afriland First Bank a publiquement annonce une integration mobile money
avec MTN (technologie "Mobile Account Connected") permettant a ses clients
de consulter leur solde et d'effectuer des operations entre compte bancaire
et compte mobile money. La detection de fraude sur les flux mobile money
est donc un enjeu operationnel directement pertinent pour ce type
d'etablissement.
Source : [Business in Cameroon — AFB et MTN lancent le mobile banking](https://www.businessincameroon.com/finance/1009-5614-cameroon-afriland-first-bank-and-mtn-launch-mobile-banking-transactions)

## Ce que ce projet ne pretend pas etre

- Il n'utilise **aucune donnee reelle de transaction bancaire ou mobile
  money**. PaySim est un simulateur calibre sur des journaux agreges, pas
  un export de transactions.
- Il ne represente **aucun systeme, aucune decision, aucune donnee
  d'Afriland First Bank ou de tout autre etablissement**.
- Les chiffres de fraude PaySim (taux de fraude, montants) sont propres au
  simulateur et ne doivent pas etre lus comme une statistique de fraude
  bancaire reelle au Cameroun ou ailleurs.
