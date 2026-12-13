"""Object list for the scale-up: the 40 ConsensusRanker objects + ~150 new GSO objects.

Selection rules (decided before any generation): distinct geometry (no colour-way duplicates of the same product),
no flat packaging / boxes / multi-object sets, coverage of the three categories. `group` ties near-duplicate products
(same toy line / mould) so CV folds keep them together. Input azimuth uses the ConsensusRanker rule
(argmax-silhouette-area azimuth at 20 deg elevation + 30 deg).
  python scripts/00_make_config.py list    -> configs/objects_new_raw.json (for 01_download_gso.py)
  python scripts/00_make_config.py choose  -> configs/objects_new.json, configs/objects_all.json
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
    ('Animal_Planet_Foam_2Headed_Dragon', 'dragon2h', T, None),
    ('Great_Dinos_Triceratops_Toy', 'triceratops', T, None),
    ('Dino_5', 'dino5', T, 'dino_n'),
    ('Weisshai_Great_White_Shark', 'shark_w', T, None),
    ('Shark', 'shark', T, None),
    ('Squirrel', 'squirrel', T, None),
    ('DRAGON_W', 'dragon_w', T, None),
    ('Fisher_price_Classic_Toys_Buzzy_Bee', 'buzzy_bee', T, None),
    ('Craftsman_Grip_Screwdriver_Phillips_Cushion', 'screwdriver', T, None),
    ('OXO_Cookie_Spatula', 'spatula', T, None),
    ('Pony_C_Clamp_1440', 'c_clamp', T, None),
    ('Magnifying_Glassassrt', 'magnifier', T, None),
    ('Remington_1_12_inch_Hair_Straightener', 'straightener', T, None),
    ('HyperX_Cloud_II_Headset_Red', 'headset_hyperx', T, None),
    ('Razer_Kraken_Pro_headset_Full_size_Black', 'headset_kraken', T, None),
    ('Focus_8643_Lime_Squeezer_10x35x188_Enamelled_Aluminum_Light', 'lime_squeezer', T, None),
    ('OXO_Soft_Works_Can_Opener_SnapLock', 'can_opener', T, None),
    ('Calphalon_Kitchen_Essentials_12_Cast_Iron_Fry_Pan_Black', 'fry_pan', T, None),
    ('Chefmate_8_Frypan', 'frypan2', T, None),
    ('BALANCING_CACTUS', 'cactus', T, None),
    ('3D_Dollhouse_Swing', 'dh_swing', T, None),
    ('3D_Dollhouse_Lamp', 'dh_lamp', T, None),
    ('3D_Dollhouse_TablePurple', 'dh_table', T, None),
    ('GARDEN_SWING', 'garden_swing', T, None),
    ('Lalaloopsy_Peanut_Big_Top_Tricycle', 'tricycle', T, None),
    ('WATER_LANDING_NET', 'net', T, None),
    ('BIRD_RATTLE', 'bird_rattle', T, None),
    ('BUNNY_RATTLE', 'bunny_rattle', T, None),
    ('HAMMER_PEG', 'hammer_peg', T, None),
    ('Avengers_Thor_PLlrpYniaeB', 'thor', T, None),
    ('SpiderMan_Titan_Hero_12Inch_Action_Figure_5Hnn4mtkFsP', 'spiderman', T, None),
    ('Rexy_Glove_Heavy_Duty_Large', 'glove', T, None),
    ('Cole_Hardware_Mini_Honey_Dipper', 'honey_dipper', T, None),
    ('Progressive_Rubber_Spatulas_3_count', 'rubber_spatulas', T, None),
    ('Mens_Santa_Cruz_Thong_in_Chocolate_La1fo2mAovE', 'thong_sandal', T, None),
    ('NAPA_VALLEY_NAVAJO_SANDAL', 'navajo_sandal', T, None),
    ('Travel_Smart_Neck_Rest_Inflatable', 'neck_rest', T, None),
    ('Spritz_Easter_Basket_Plastic_Teal', 'easter_basket', T, None),
    ('Toysmith_Windem_Up_Flippin_Animals_Dog', 'windup_dog', T, None),
    ('Victor_Reversible_Bookend', 'bookend', T, None),
    ('Ocedar_Snap_On_Dust_Pan_And_Brush_1_ct', 'dustpan', H, None),
    ('Remington_TStudio_Hair_Dryer', 'hair_dryer', H, None),
    ('Playmates_nickelodeon_teenage_mutant_ninja_turtles_shredder', 'shredder', H, 'tmnt'),
    ('Imaginext_Castle_Ogre', 'ogre', H, None),
    ('Marvel_Avengers_Titan_Hero_Series_Doctor_Doom', 'doom', H, None),
    ('Nickelodeon_Teenage_Mutant_Ninja_Turtles_Leonardo', 'leonardo', H, 'tmnt'),
    ('Nickelodeon_Teenage_Mutant_Ninja_Turtles_Raphael', 'raphael', H, 'tmnt'),
    ('Playmates_Industrial_CoSplinter_Teenage_Mutant_Ninja_Turtle_Action_Figure', 'splinter', H, 'tmnt'),
    ('Nickelodeon_The_Spongebob_Movie_PopAPart_Spongebob', 'spongebob', H, None),
    ('Android_Lego', 'android_lego', H, None),
    ('Avengers_Gamma_Green_Smash_Fists', 'hulk_fists', H, None),
    ('3D_Dollhouse_Happy_Brother', 'dh_brother', H, None),
    ('3D_Dollhouse_Sofa', 'dh_sofa', H, None),
    ('GRANDFATHER_DOLL', 'grandfather', H, 'doll'),
    ('GRANDMOTHER', 'grandmother', H, 'doll'),
    ('Sootheze_Cold_Therapy_Elephant', 'plush_elephant', H, None),
    ('Sootheze_Toasty_Orca', 'plush_orca', H, None),
    ('Lovable_Huggable_Cuddly_Boutique_Teddy_Bear_Beige', 'teddy', H, None),
    ('DANCING_ALLIGATOR', 'alligator', H, None),
    ('My_First_Wiggle_Crocodile', 'croc_toy', H, None),
    ('My_First_Rolling_Lion', 'rolling_lion', H, None),
    ('CHICKEN_NESTING', 'chicken_nest', H, None),
    ('LACING_SHEEP', 'sheep', H, None),
    ('MONKEY_BOWLING', 'monkey_bowling', H, None),
    ('OWL_SORTER', 'owl', H, None),
    ('SIT_N_WALK_PUPPY', 'puppy', H, None),
    ('STACKING_BEAR', 'stacking_bear', H, None),
    ('My_First_Animal_Tower', 'animal_tower', H, None),
    ('POUNDING_MUSHROOMS', 'mushrooms', H, None),
    ('SHAPE_SORTER', 'shape_sorter', H, None),
    ('Circo_Fish_Toothbrush_Holder_14995988', 'fish_holder', H, None),
    ('Vtech_Roll_Learn_Turtle', 'vtech_turtle', H, None),
    ('Vtech_Cruise_Learn_Car_25_Years', 'vtech_car', H, None),
    ('BABY_CAR', 'baby_car', H, None),
    ('CARSII', 'cars2', H, None),
    ('CAR_CARRIER_TRAIN', 'car_carrier', H, None),
    ('CITY_TAXI_POLICE_CAR', 'taxi_police', H, None),
    ('COAST_GUARD_BOAT', 'coast_guard', H, None),
    ('FIRE_ENGINE', 'fire_engine', H, 'fire'),
    ('MINI_FIRE_ENGINE', 'mini_fire_engine', H, 'fire'),
    ('MINI_ROLLER', 'mini_roller', H, None),
    ('HAPPY_ENGINE', 'happy_engine', H, None),
    ('BUNNY_RACER', 'bunny_racer', H, 'racer'),
    ('Sonny_School_Bus', 'sonny_bus', H, None),
    ('SPEED_BOAT', 'speed_boat', H, None),
    ('SORTING_BUS', 'sorting_bus', H, None),
    ('SORTING_TRAIN', 'sorting_train', H, None),
    ('Thomas_Friends_Woodan_Railway_Henry', 'henry', H, 'thomas'),
    ('Thomas_Friends_Wooden_Railway_Porter_5JzRhMm3a9o', 'porter', H, 'thomas'),
    ('PEEKABOO_ROLLER', 'peekaboo_roller', H, None),
    ('Melissa_Doug_Cart_Turtle_Block', 'turtle_cart', H, None),
    ('Granimals_20_Wooden_ABC_Blocks_Wagon', 'wagon', H, None),
    ('Black_Decker_Stainless_Steel_Toaster_4_Slice', 'toaster4', H, None),
    ('Black_and_Decker_TR3500SD_2Slice_Toaster', 'toaster2', H, None),
    ('Black_and_Decker_PBJ2000_FusionBlade_Blender_Jars', 'blender_jars', H, None),
    ('TriStar_Products_PPC_Power_Pressure_Cooker_XL_in_Black', 'pressure_cooker', H, None),
    ('Aroma_Stainless_Steel_Milk_Frother_2_Cup', 'milk_frother', H, None),
    ('Crosley_Alarm_Clock_Vintage_Metal', 'alarm_clock', H, None),
    ('Nikon_1_AW1_w11275mm_Lens_Silver', 'camera', H, None),
    ('Razer_Naga_MMO_Gaming_Mouse', 'mouse_naga', H, None),
    ('Razer_Taipan_White_Ambidextrous_Gaming_Mouse', 'mouse_taipan', H, None),
    ('Jansport_School_Backpack_Blue_Streak', 'backpack', H, None),
    ('Ortho_Forward_Facing', 'car_seat', H, None),
    ('ProSport_Harness_to_Booster_Seat', 'booster_seat', H, None),
    ('Rubbermaid_Large_Drainer', 'drainer', H, None),
    ('Target_Basket_Medium', 'basket', H, None),
    ('RJ_Rabbit_Easter_Basket_Blue', 'rabbit_basket', H, None),
    ('Markings_Desk_Caddy', 'desk_caddy', H, None),
    ('Mist_Wipe_Warmer', 'wipe_warmer', H, None),
    ('Full_Circle_Happy_Scraps_Out_Collector_Gray', 'scraps_collector', H, None),
    ('Grreat_Choice_Dog_Double_Dish_Plastic_Blue', 'double_dish', H, None),
    ('ASICS_GEL1140V_WhiteBlackSilver', 'asics1140', H, None),
    ('Reebok_KAMIKAZE_II_MID', 'kamikaze', H, None),
    ('Reebok_PUMP_OMNI_LITE_HLS', 'pump_omni', H, None),
    ('Reebok_ZIGTECH_SHARK_MAYHEM360', 'zigtech', H, None),
    ('Timberland_Mens_Earthkeepers_Newmarket_6Inch_Cupsole_Boot', 'timberland_boot', H, None),
    ('UGG_Classic_Tall_Womens_Boots_Chestnut_7', 'ugg_tall', H, None),
    ('Tory_Burch_Kiernan_Riding_Boot', 'riding_boot', H, None),
    ('Womens_Hikerfish_Boot_in_Black_Leopard_bVSNY1Le1sm', 'hikerfish', H, None),
    ('MARTIN_WEDGE_LACE_BOOT', 'wedge_boot', H, None),
    ('adizero_F50_TRX_FG_LEA', 'f50_cleat', H, None),
    ('Cream_Tieks_Italian_Leather_Ballet_Flats', 'ballet_flat', H, None),
    ('Mens_Tremont_Kiltie_Tassel_Loafer_in_Black_Amaretto', 'loafer', H, None),
    ('REEF_BANTU', 'reef_bantu', H, None),
    ('adiZero_Slide_2_SC', 'slide', H, None),
    ('Womens_Teva_Capistrano_Bootie', 'teva_bootie', H, None),
    ('DPC_Handmade_Hat_Brown', 'hat', S, None),
    ('JBL_Charge_Speaker_portable_wireless_wired_Green', 'jbl_speaker', S, None),
    ('Cole_Hardware_School_Bell_Solid_Brass_38', 'school_bell', S, None),
    ('ACE_Coffee_Mug_Kristen_16_oz_cup', 'mug_ace', S, None),
    ('Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White', 'mug_bead', S, None),
    ('Threshold_Porcelain_Pitcher_White', 'pitcher', S, None),
    ('Threshold_Bead_Cereal_Bowl_White', 'cereal_bowl', S, None),
    ('Now_Designs_Bowl_Akita_Black', 'akita_bowl', S, None),
    ('Footed_Bowl_Sand', 'footed_bowl', S, None),
    ('Sea_to_Summit_Xl_Bowl', 'summit_bowl', S, None),
    ('Ecoforms_Plant_Container_URN_NAT', 'urn', S, None),
    ('Central_Garden_Flower_Pot_Goo_425', 'flower_pot', S, None),
    ('Cole_Hardware_Orchid_Pot_85', 'orchid_pot', S, None),
    ('Cole_Hardware_Electric_Pot_Cabana_55', 'electric_pot', S, None),
    ('Nordic_Ware_Original_Bundt_Pan', 'bundt_pan', S, None),
    ('Top_Paw_Dog_Bowl_Blue_Paw_Bone_Ceramic_25_fl_oz_total', 'dog_bowl', S, None),
    ('Weston_No_22_Cajun_Jerky_Tonic_12_fl_oz_nLj64ZnGwDh', 'bottle2', S, 'weston'),
    ('Kong_Puppy_Teething_Rubber_Small_Pink', 'kong', S, None),
    ('STACKING_RING', 'stacking_ring', S, None),
    ('Hefty_Waste_Basket_Decorative_Bronze_85_liter', 'waste_basket', S, None),
    ('BIA_Cordon_Bleu_White_Porcelain_Utensil_Holder_900028', 'utensil_holder', S, None),
    ('HeavyDuty_Flashlight', 'flashlight', S, None),
    ('Toys_R_Us_Treat_Dispenser_Smart_Puzzle_Foobler', 'foobler', S, None),
]
# groups that link new objects to existing ones
OLD_GROUPS = {'bottle': 'weston', 'chicken_racer': 'racer', 'fire_truck': 'fire', 'dino3': 'dino_n', 'dino4': 'dino_n'}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'list'
    cfg = os.path.join(HERE, 'configs')
    old = json.load(open(os.path.join(ROOT, 'ConsensusRanker', 'configs', 'objects_all.json')))['objects']
    old_short = {o['short'] for o in old}
    shorts = [s for _, s, _, _ in NEW]
    assert len(set(shorts)) == len(shorts) and not (set(shorts) & old_short)
    if mode == 'list':
        objs = [{'name': n, 'short': s, 'category': c, 'group': g or s} for n, s, c, g in NEW]
        json.dump({'objects': objs}, open(os.path.join(cfg, 'objects_new_raw.json'), 'w'), indent=1)
        print(len(objs), 'new objects')
        return
    from pilot.common import GSO_DIR
    from pilot.meshio import load_gso, normalize_unit_box
    from pilot.render import Renderer, make_camera
    r = Renderer()
    new = []
    for o in json.load(open(os.path.join(cfg, 'objects_new_raw.json')))['objects']:
        d = os.path.join(GSO_DIR, o['name'])
        if not os.path.exists(os.path.join(d, 'meshes', 'model.obj')):
            print('missing (download failed?)', o['name']); continue
        m = load_gso(d)
        m = m.transformed(normalize_unit_box(m.verts))
        areas = [r.render(m, make_camera(az, 20.0, res=128))[1].mean() for az in range(0, 360, 15)]
        az_star = 15 * int(np.argmax(areas))
        o['input_azimuth_deg'] = (az_star + 30) % 360
        o['source'] = 'scaleup'
        new.append(o)
    for o in old:
        o['group'] = OLD_GROUPS.get(o['short'], o['short'])
    json.dump({'objects': new}, open(os.path.join(cfg, 'objects_new.json'), 'w'), indent=1)
    json.dump({'_comment': '40 ConsensusRanker objects + scale-up objects; group = CV grouping key',
               'objects': old + new}, open(os.path.join(cfg, 'objects_all.json'), 'w'), indent=1)
    print(len(new), 'new;', len(old) + len(new), 'total')


if __name__ == '__main__' and (len(sys.argv) < 2 or sys.argv[1] != 'prune'):
    main()


# ---- after visual inspection of the GT input renders (before any generation) ----
DROP = {'triceratops': 'GSO entry is an Android figure (duplicate of android)',
        'headset_hyperx': 'packaging box', 'neck_rest': 'packaging', 'blender_jars': 'packaging box',
        'wipe_warmer': 'packaging box', 'net': 'multi-piece set', 'animal_tower': 'multi-piece set',
        'shape_sorter': 'multi-piece set', 'happy_engine': 'multi-piece set', 'cars2': 'two separate cars',
        'taxi_police': 'two separate cars', 'monkey_bowling': 'three separate pins', 'spongebob': 'scattered pieces'}
RECAT = {'dragon_w': 'hidden_back', 'fry_pan': 'symmetric', 'booster_seat': 'symmetric', 'camera': 'symmetric',
         'thor': 'hidden_back', 'dh_swing': 'hidden_back'}   # GSO name does not match the actual mesh
REGROUP = {'android_lego': 'android'}


def prune():
    cfg = os.path.join(HERE, 'configs')
    for fn in ['objects_new.json', 'objects_all.json']:
        d = json.load(open(os.path.join(cfg, fn)))
        objs = [o for o in d['objects'] if o['short'] not in DROP]
        for o in objs:
            o['category'] = RECAT.get(o['short'], o['category'])
            o['group'] = REGROUP.get(o['short'], o.get('group', o['short']))
            if o['short'] == 'android':
                o['group'] = 'android'
        d['objects'] = objs
        d['dropped_after_inspection'] = DROP
        json.dump(d, open(os.path.join(cfg, fn), 'w'), indent=1)
        print(fn, len(objs))


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'prune':
    prune()
