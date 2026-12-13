"""Batch 3 of the scale-up: a second, fresh held-out set of GSO objects (selected 2026-11-13, before any generation).

Same selection rules as 00_make_config.py: distinct geometry (one colour-way per product / mould), no packaging, boxes,
board-game boxes, flat cloth, or multi-piece sets. `group` ties near-duplicates, including links to objects already in
objects_all.json (so a batch-3 object never sits in a different CV fold from its near-twin).
  python scripts/00b_make_config_b3.py list    -> configs/objects_b3_raw.json (for 01_download_gso.py)
  python scripts/00b_make_config_b3.py choose  -> configs/objects_b3.json, configs/objects_all3.json
  python scripts/00b_make_config_b3.py prune   -> drop objects that fail visual inspection of the GT input render
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
FC = os.path.join(ROOT, 'FeasibilityCheck')
sys.path.insert(0, FC)

T, H, S = 'thin_parts', 'hidden_back', 'symmetric'
NEW = [  # (GSO name, short, category, group or None)
    # ---- thin parts ----
    ('JS_WINGS_20_BLACK_FLAG', 'js_wings', T, None),
    ('InterDesign_Over_Door', 'over_door_hook', T, None),
    ('The_Scooper_Hooper', 'scooper', T, None),
    ('Spectrum_Wall_Mount', 'wall_mount', T, None),
    ('Tune_Belt_Sport_Armband_For_Samsung_Galaxy_S3', 'armband', T, None),
    ('DPC_Thinsulate_Isolate_Gloves_Brown', 'glove2', T, None),
    ('Razer_Kraken_71_Chroma_headset_Full_size_Black', 'headset_kraken71', T, 'headset_kraken'),
    ('Asus_80211ac_DualBand_Gigabit_Wireless_Router_RTAC68R', 'router_asus', T, None),
    ('Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router', 'router_nighthawk', T, None),
    ('TOOL_BELT', 'tool_belt', T, None),
    ('OVAL_XYLOPHONE', 'xylophone', T, None),
    ('REEF_BRAIDED_CUSHION', 'reef_braided', T, None),
    ('Reebok_COMFORT_REEFRESH_FLIP', 'reebok_flip', T, None),
    ('Reef_Star_Cushion_Flipflops_Size_8_Black', 'reef_star', T, None),
    ('Santa_Cruz_Mens', 'santa_cruz_sandal', T, 'thong_sandal'),
    ('Samoa_onepiece', 'samoa_sandal', T, None),
    ('Chelsea_BlkHeelPMP_DwxLtZNxLZZ', 'heel_pump', T, None),
    # ---- hidden back: toys / household / electronics ----
    ('3D_Dollhouse_Refrigerator', 'dh_fridge', H, None),
    ('3D_Dollhouse_Sink', 'dh_sink', H, None),
    ('LADYBUG_BEAD', 'ladybug', H, None),
    ('MIRACLE_POUNDING', 'miracle_pounding', H, None),
    ('PUNCH_DROP', 'punch_drop', H, None),
    ('TWISTED_PUZZLE', 'twisted_puzzle', H, None),
    ('TWIST_SHAPE', 'twist_shape', H, None),
    ('SNAIL_MEASURING_TAPE', 'snail_tape', H, None),
    ('HAMMER_BALL', 'hammer_ball', H, None),
    ('Lego_Friends_Mia', 'lego_mia', H, None),
    ('Nickelodeon_Teenage_Mutant_Ninja_Turtles_Michelangelo', 'michelangelo', H, 'tmnt'),
    ('Thomas_Friends_Wooden_Railway_Talking_Thomas_z7yi7UFHJRj', 'thomas', H, 'thomas'),
    ('Melissa_Doug_Pound_and_Roll', 'pound_roll', H, None),
    ('Melissa_Doug_Shape_Sorting_Clock', 'sorting_clock', H, None),
    ('Nintendo_2DS_Crimson_Red', 'n2ds', H, None),
    ('BlackBlack_Nintendo_3DSXL', 'n3dsxl', H, None),
    ('Razer_Abyssus_Ambidextrous_Gaming_Mouse', 'mouse_abyssus', H, None),
    ('Razer_BlackWidow_Ultimate_2014_Mechanical_Gaming_Keyboard', 'keyboard_razer', H, None),
    ('Kanex_MultiSync_Wireless_Keyboard', 'keyboard_kanex', H, None),
    ('Netgear_Ac1750_Router_Wireless_Dual_Band_Gigabit_Router', 'router_netgear', H, None),
    ('SAPPHIRE_R7_260X_OC', 'gpu_card', H, None),
    ('Markings_Letter_Holder', 'letter_holder', H, 'desk_caddy'),
    ('Poppin_File_Sorter_Blue', 'file_sorter', H, None),
    ('Room_Essentials_Dish_Drainer_Collapsible_White', 'dish_drainer', H, None),
    ('Sterilite_Caddy_Blue_Sky_17_58_x_12_58_x_9_14', 'caddy', H, None),
    ('Smith_Hawken_Woven_BasketTray_Organizer_with_3_Compartments_95_x_9_x_13', 'basket_tray', H, None),
    ('Threshold_Porcelain_Spoon_Rest_White', 'spoon_rest', H, None),
    ('Threshold_Bamboo_Ceramic_Soap_Dish', 'soap_dish', H, None),
    ('Corningware_CW_by_Corningware_3qt_Oblong_Casserole_Dish_Blue', 'casserole', H, None),
    ('Cole_Hardware_Butter_Dish_Square_Red', 'butter_dish', H, None),
    ('Digital_Camo_Double_Decker_Lunch_Bag', 'lunch_bag_camo', H, None),
    ('Embark_Lunch_Cooler_Blue', 'lunch_cooler', H, None),
    ('Olive_Kids_Birdie_Sidekick_Backpack', 'olive_backpack', H, None),
    ('Olive_Kids_Dinosaur_Land_Lunch_Box', 'olive_lunchbox', H, None),
    ('Big_Dot_Aqua_Pencil_Case', 'pencil_case', H, None),
    ('US_Army_Stash_Lunch_Bag', 'army_lunch_bag', H, None),
    ('Paul_Frank_Dot_Lunch_Box', 'pf_lunchbox', H, None),
    # ---- hidden back: footwear (one colour-way per model) ----
    ('11pro_SL_TRX_FG', 'cleat_11pro', H, 'f50_cleat'),
    ('Predator_LZ_TRX_FG', 'cleat_predator', H, 'f50_cleat'),
    ('ASICS_GELAce_Pro_Pearl_WhitePink', 'asics_ace', H, None),
    ('ASICS_HyperRocketgirl_SP_5_WhiteMalibu_BlueBlack', 'asics_spike', H, None),
    ('Ghost_6_Color_BlckWhtLavaSlvrCitrus_Size_80', 'brooks_ghost', H, None),
    ('Cascadia_8_Color_AquariusHibscsBearingSeaBlk_Size_50', 'brooks_cascadia', H, None),
    ('Chelsea_lo_fl_rdheel_nQ0LPNF1oMw', 'chelsea_flat', H, None),
    ('Colton_Wntr_Chukka_y4jO0I8JQFW', 'colton_chukka', H, None),
    ('Court_Attitude', 'court_attitude', H, None),
    ('D_ROSE_773_II_Kqclsph05pE', 'drose', H, None),
    ('LEUCIPPUS_ADIPURE', 'leucippus', H, None),
    ('GIRLS_DECKHAND', 'girls_deckhand', H, None),
    ('SAMBA_HEMP', 'samba', H, None),
    ('SUPERSTAR_CLR', 'superstar', H, None),
    ('TERREX_FAST_X_GTX', 'terrex_gtx', H, 'terrex'),
    ('TOP_TEN_HI', 'top_ten', H, None),
    ('ZX700_lYiwcTIekXk', 'zx700', H, None),
    ('adizero_5Tool_25', 'adizero_5tool', H, None),
    ('Great_Jones_Wingtip', 'great_jones', H, None),
    ('Rayna_BootieWP', 'rayna_bootie', H, None),
    ('Mens_Billfish_Slip_On_in_Coffee_e8bPKE9Lfgo', 'billfish_slipon', H, None),
    ('Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_9d05GG33QQQ', 'mako_moc', H, None),
    ('Mens_Gold_Cup_ASV_Capetown_Penny_Loafer_in_Black_EjPnk3E8fCs', 'penny_loafer', H, None),
    ('Womens_Betty_Chukka_Boot_in_Navy_aEE8OqvMII4', 'betty_chukka', H, None),
    ('Womens_Canvas_Bahama_in_Black', 'bahama', H, None),
    ('Reebok_BREAKPOINT_MID', 'reebok_breakpoint', H, None),
    ('Reebok_DMX_MAX_PLUS_RAINWALKER', 'reebok_rainwalker', H, None),
    ('Reebok_R_CROSSFIT_OLY_UFORM', 'reebok_oly', H, None),
    ('Reebok_ZIGSTORM', 'reebok_zigstorm', H, None),
    ('Timberland_Mens_Earthkeepers_Stormbuck_Chukka', 'timberland_chukka', H, None),
    ('Timberland_Mens_Classic_2Eye_Boat_Shoe', 'timberland_boat', H, None),
    ('UGG_Bailey_Bow_Womens_Clogs_Black_7', 'ugg_clog', H, None),
    ('UGG_Bailey_Button_Womens_Boots_Black_7', 'ugg_button', H, None),
    ('UGG_Jena_Womens_Java_7', 'ugg_jena', H, None),
    ('Tory_Burch_Sabe_65mm_Bootie_Split_Suede_in_Caramel', 'sabe_bootie', H, None),
    # ---- symmetric ----
    ('Bradshaw_International_11642_7_Qt_MP_Plastic_Bowl', 'plastic_bowl', S, None),
    ('BIA_Porcelain_Ramekin_With_Glazed_Rim_35_45_oz_cup', 'ramekin_bia', S, 'ramekin'),
    ('Utana_5_Porcelain_Ramekin_Large', 'ramekin_utana', S, 'ramekin'),
    ('Chef_Style_Round_Cake_Pan_9_inch_pan', 'cake_pan', S, None),
    ('Cole_Hardware_Deep_Bowl_Good_Earth_1075', 'deep_bowl', S, None),
    ('Cole_Hardware_Flower_Pot_1025', 'flower_pot2', S, None),
    ('Cole_Hardware_Plant_Saucer_Glazed_9', 'plant_saucer', S, None),
    ('Curver_Storage_Bin_Black_Small', 'storage_bin', S, None),
    ('DPC_tropical_Trends_Hat', 'hat2', S, 'hat'),
    ('Down_To_Earth_Orchid_Pot_Ceramic_Lime', 'orchid_pot2', S, None),
    ('Ecoforms_Plant_Bowl_Atlas_Low', 'eco_atlas', S, None),
    ('Ecoforms_Plant_Container_QP6CORAL', 'eco_quadra', S, None),
    ('Ecoforms_Plant_Container_S24NATURAL', 'eco_s24', S, None),
    ('Ecoforms_Plant_Plate_S11Turquoise', 'eco_plate', S, None),
    ('Ecoforms_Cup_B4_SAN', 'eco_cup', S, None),
    ('Ecoforms_Plant_Container_12_Pot_Nova', 'eco_nova', S, None),
    ('Ecoforms_Garden_Pot_GP16ATurquois', 'eco_gp16', S, None),
    ('Grreatv_Choice_Dog_Bowl_Gray_Bones_Plastic_20_fl_oz_total', 'dog_bowl_plastic', S, None),
    ('In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta', 'saver_ring', S, None),
    ('Logitech_Ultimate_Ears_Boom_Wireless_Speaker_Night_Black', 'ue_boom', S, None),
    ('Room_Essentials_Mug_White_Yellow', 'mug_re', S, None),
    ('Room_Essentials_Salad_Plate_Turquoise', 'salad_plate', S, None),
    ('Sapota_Threshold_4_Ceramic_Round_Planter_Red', 'sapota_planter', S, None),
    ('Snack_Catcher_Snack_Dispenser', 'snack_catcher', S, None),
    ('Threshold_Basket_Natural_Finish_Fabric_Liner_Small', 'threshold_basket', S, None),
    ('Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring', 'dinner_plate', S, None),
    ('Threshold_Porcelain_Serving_Bowl_Coupe_White', 'serving_bowl', S, None),
    ('Threshold_Tray_Rectangle_Porcelain', 'tray', S, None),
    ('Top_Paw_Dog_Bow_Bone_Ceramic_13_fl_oz_total', 'dog_bowl_small', S, 'dog_bowl'),
    ('Vtech_Stack_Sing_Rings_636_Months', 'vtech_rings', S, None),
    ('Xyli_Pure_Xylitol', 'xylitol_bottle', S, 'supp_bottle'),
    ('CoQ10', 'coq10', S, 'supp_bottle'),
    ('Twinlab_100_Whey_Protein_Fuel_Chocolate', 'whey_tub', S, None),
    ('Nestle_Nesquik_Chocolate_Powder_Flavored_Milk_Additive_109_Oz_Canister', 'nesquik', S, None),
    ('Black_Elderberry_Syrup_54_oz_Gaia_Herbs', 'elderberry', S, None),
    ('Phillips_Milk_of_Magnesia_Saline_Laxative_Liquid_Original', 'magnesia', S, None),
    ('Marc_Anthony_Strictly_Curls_Curl_Envy_Perfect_Curl_Cream_6_fl_oz_bottle', 'curl_cream', S, None),
    ('Perricone_MD_Cold_Plasma', 'cold_plasma', S, None),
    ('Shurtape_Gaffers_Tape_Silver_2_x_60_yd', 'gaffer_tape', S, None),
    ('Pennington_Electric_Pot_Cabana_4', 'electric_pot2', S, 'electric_pot'),
]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'list'
    cfg = os.path.join(HERE, 'configs')
    prev = json.load(open(os.path.join(cfg, 'objects_all.json')))['objects']
    prev_short = {o['short'] for o in prev}
    prev_name = {o['name'] for o in prev}
    shorts = [s for _, s, _, _ in NEW]
    assert len(set(shorts)) == len(shorts), 'duplicate short'
    assert not (set(shorts) & prev_short), set(shorts) & prev_short
    assert not ({n for n, *_ in NEW} & prev_name)
    if mode == 'list':
        objs = [{'name': n, 'short': s, 'category': c, 'group': g or s} for n, s, c, g in NEW]
        json.dump({'objects': objs}, open(os.path.join(cfg, 'objects_b3_raw.json'), 'w'), indent=1)
        print(len(objs), 'batch-3 objects')
        return
    if mode == 'prune':
        return prune()
    from pilot.common import GSO_DIR
    from pilot.meshio import load_gso, normalize_unit_box
    from pilot.render import Renderer, make_camera
    r = Renderer()
    new = []
    for o in json.load(open(os.path.join(cfg, 'objects_b3_raw.json')))['objects']:
        d = os.path.join(GSO_DIR, o['name'])
        if not os.path.exists(os.path.join(d, 'meshes', 'model.obj')):
            print('missing (download failed?)', o['name']); continue
        m = load_gso(d)
        m = m.transformed(normalize_unit_box(m.verts))
        areas = [r.render(m, make_camera(az, 20.0, res=128))[1].mean() for az in range(0, 360, 15)]
        az_star = 15 * int(np.argmax(areas))
        o['input_azimuth_deg'] = (az_star + 30) % 360
        o['source'] = 'scaleup_b3'
        new.append(o)
    json.dump({'objects': new}, open(os.path.join(cfg, 'objects_b3.json'), 'w'), indent=1)
    json.dump({'_comment': 'objects_all.json (old 40 + new 136) + batch 3; group = CV grouping key',
               'objects': prev + new}, open(os.path.join(cfg, 'objects_all3.json'), 'w'), indent=1)
    print(len(new), 'batch-3;', len(prev) + len(new), 'total')


# ---- filled in after visual inspection of the GT input renders (before any generation) ----
PKG = 'packaging box (GSO scan is the retail box)'
DROP = {'armband': PKG, 'headset_kraken71': PKG, 'router_asus': PKG, 'router_nighthawk': PKG, 'router_netgear': PKG,
        'gpu_card': PKG, 'elderberry': PKG, 'curl_cream': PKG, 'cold_plasma': PKG,
        'scooper': 'multi-piece set on a mat', 'lego_mia': 'multi-piece set', 'glove2': 'two separate gloves',
        'twist_shape': 'loose pieces on a tray', 'dh_fridge': 'untextured featureless block',
        'dh_sink': 'untextured featureless block'}
RECAT = {'santa_cruz_sandal': 'hidden_back', 'samoa_sandal': 'hidden_back'}   # mesh is a closed shoe, not a sandal


def prune():
    cfg = os.path.join(HERE, 'configs')
    for fn in ['objects_b3.json', 'objects_all3.json']:
        d = json.load(open(os.path.join(cfg, fn)))
        objs = [o for o in d['objects'] if o['short'] not in DROP]
        for o in objs:
            o['category'] = RECAT.get(o['short'], o['category'])
        d['objects'] = objs
        d['dropped_after_inspection_b3'] = DROP
        json.dump(d, open(os.path.join(cfg, fn), 'w'), indent=1)
        print(fn, len(objs))


if __name__ == '__main__':
    main()
