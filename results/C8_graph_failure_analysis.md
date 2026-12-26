
==============================================================================
STEP 8 - Graph failure analysis (fault injection: each safeguard is switched off, the failure is OBSERVED, then the fix is shown)
==============================================================================
  Production configuration on MH1-MH3: all 3 answers exactly match the hand-derived expectations (see STEP 6), so NO failure occurred in normal operation.
  To prove the safeguards are needed, each is disabled below. These are fault-injection runs, not accidents.

[F1] Category : Stale edge
     Question : Which warehouses currently hold stock of products affected by the VoltCell recall?
     Expected : ['Bengaluru Hub', 'Delhi Hub']
     Actual   : ['Bengaluru Hub', 'Bengaluru North Depot', 'Delhi Hub', 'Pune Hub']   <- observed with the safeguard OFF
     Path     : (VoltCell Ltd)-SUPPLIES[components.csv]->(VC-18650-B battery cell)-USED_IN[BOM-2024-PB20, 2024-06-01..open]->(NovaPower 20K)-STOCKED_AT[WMS-EXPORT-2025-07, 2024-06-01..2025-05-31]->(Pune Hub); (VC-18650-B battery cell) is AFFECTED by RCL-2025-03 [NOTICE-RECALL-2025-03]
     Root cause: valid_from/valid_to ignored: NovaPower 20K STOCKED_AT Pune Hub ended 2025-05-31 and CMP-01 USED_IN NovaWatch S ended 2025-02-28
     Fix      : Traversal.step() filters every edge by as-of date / recall window
     Result after fix: ['Bengaluru Hub', 'Delhi Hub']

[F2] Category : Over-expansion
     Question : Which warehouses currently hold stock of products affected by the VoltCell recall?
     Expected : ['Bengaluru Hub', 'Delhi Hub']
     Actual   : ['Bengaluru Hub', 'Bengaluru North Depot', 'Delhi Hub']   <- observed with the safeguard OFF
     Path     : (VoltCell Ltd)-SUPPLIES[components.csv]->(VC-2200 battery cell)-USED_IN[BOM-2025-WS, 2025-03-01..open]->(NovaWatch S)-STOCKED_AT[WMS-EXPORT-2025-07, 2025-01-01..open]->(Bengaluru North Depot)
     Root cause: traversal followed EVERY component of VoltCell (not only the recalled one): 4 paths instead of 3; VC-2200 (not recalled) pulled in NovaWatch S -> Bengaluru North Depot
     Fix      : relationship/constraint allow-list: only components reached via AFFECTS; plus hop (<=4) and result (<=50) bounds
     Result after fix: ['Bengaluru Hub', 'Delhi Hub']

[F3] Category : Wrong merge
     Question : Which products are stocked at 'Bengaluru North Hub'?
     Expected : ['NovaWatch S']
     Actual   : ['NovaPhone 12', 'NovaPower 20K']   <- observed with the safeguard OFF
     Path     : naive fuzzy match 'Bengaluru North Hub' -> WH-BLR (Bengaluru Hub, similarity 0.81)
     Root cause: string-similarity auto-merge treated a DIFFERENT warehouse as an alias
     Fix      : exact alias table + type constraint; unknown mention returns no match + suggestions for human review
     Result after fix: strict resolve -> None; suggestions [('WH-BLR', 'Bengaluru Hub', 0.67), ('WH-BLN', 'Bengaluru North Depot', 0.5)]

[F4] Category : Hallucinated relationship
     Question : Which warehouses currently hold products that contain any component supplied by VoltCell Ltd?
     Expected : ['Bengaluru Hub', 'Delhi Hub', 'Bengaluru North Depot']
     Actual   : ['Bengaluru Hub', 'Bengaluru North Depot', 'Delhi Hub', 'Mumbai Hub']   <- observed with the safeguard OFF
     Path     : (VoltCell Ltd)-SUPPLIES[NOTICE-RECALL-2025-03]->(14-inch OLED panel)-USED_IN[BOM-2024-NBA, 2024-01-01..open]->(NovaBook Air 14)-STOCKED_AT[WMS-EXPORT-2025-07, 2024-01-01..open]->(Mumbai Hub)
     Root cause: ontology-valid but FALSE triple (VoltCell SUPPLIES 14-inch OLED panel, conf 0.55) accepted because cardinality check was off; made Mumbai Hub look like a VoltCell warehouse
     Fix      : cardinality rule (one supplier per component) at load time + MIN_LLM_CONFIDENCE 0.80 at traversal time
     Result after fix: ['Bengaluru Hub', 'Bengaluru North Depot', 'Delhi Hub']

[F5] Category : Unauthorised traversal
     Question : Which VoltCell-supplied products has Asha Rao purchased?  (role=customer)
     Expected : abstain (PURCHASED edge is personal data)
     Actual   : ['NovaPhone 12']   <- observed with the safeguard OFF
     Path     : (VoltCell Ltd)-SUPPLIES[components.csv]->(VC-18650-B battery cell)-USED_IN[BOM-2025-PH12, 2025-01-01..open]->(NovaPhone 12)<-PURCHASED[ORD-1001, 2025-04-12..open]-(Asha Rao)
     Root cause: permission checked only on the final answer node (Product = public) instead of on every hop (the Customer-PURCHASED->Product hop is personal data)
     Fix      : Traversal.step() checks the role grant before EVERY relationship expansion
     Result after fix: I don't know based on the available documents. (traversal blocked for role 'customer': PUR

[F6] Category : Missing entity
     Question : Which warehouses currently hold stock of products affected by the VoltCell recall?
     Expected : ['Bengaluru Hub', 'Delhi Hub']
     Actual   : ['Bengaluru Hub']   <- observed with the safeguard OFF
     Path     : (no path to Delhi Hub: node absent)
     Root cause: warehouses.csv lacked WH-DEL, so product_warehouses.csv rows pointing at 'Delhi Warehouse' could not attach; the answer was silently INCOMPLETE
     Fix      : loader validates every reference and PRINTS/COUNTS unresolved rows (build_problems) so the gap is visible and the run can be failed in CI: product_warehouses.csv line 3: warehouse_ref 'Delhi Warehouse' does not resolve to any Warehouse node - row NOT loaded; product_warehouses.csv line 8: warehouse_ref 'Delhi Hub' does not resolve to any Warehouse node - row NOT loaded
     Result after fix: after restoring warehouses.csv: ['Bengaluru Hub', 'Delhi Hub']

  Categories NOT observed in the production configuration: all six (Missing entity, Wrong merge, Hallucinated relationship, Stale edge,
  Over-expansion, Unauthorised traversal) - each appeared only when its safeguard was disabled above. No failure category was invented.
