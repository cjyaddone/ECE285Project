"""Build configs/objects_all.json: the 10 pilot objects (unchanged) + new GSO objects for the ranker experiment.

New objects get an automatic, reproducible input azimuth (the pilot picked azimuths by eye):
    az* = argmax_az silhouette area at 20 deg elevation (15 deg steps), then az_in = az* + 30 deg
i.e. a three-quarter view offset from the broadest profile, so a substantial part of the object is hidden.
Requires the GSO meshes to be downloaded first (FeasibilityCheck/scripts/01_download_gso.py --config <new json>).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FC = os.path.join(os.path.dirname(HERE), 'FeasibilityCheck')
sys.path.insert(0, FC)

NEW = {  # GSO name -> (short, category)
    'Schleich_Allosaurus': ('allosaurus', 'thin_parts'),
    'Schleich_Bald_Eagle': ('eagle', 'thin_parts'),
    'Schleich_Lion_Action_Figure': ('lion', 'thin_parts'),
    'Schleich_S_Bayala_Unicorn_70432': ('unicorn', 'thin_parts'),
    'Schleich_Therizinosaurus_ln9cruulPqc': ('therizinosaurus', 'thin_parts'),
    'Schleich_Hereford_Bull': ('bull', 'thin_parts'),
    'Schleich_African_Black_Rhino': ('rhino', 'thin_parts'),
    'Dino_3': ('dino3', 'thin_parts'),
    'Dino_4': ('dino4', 'thin_parts'),
    'Kotobuki_Saucer_Dragon_Fly': ('saucer', 'symmetric'),
    'My_Little_Pony_Princess_Celestia': ('pony', 'thin_parts'),
    'HELICOPTER': ('helicopter', 'thin_parts'),
    'TURBOPROP_AIRPLANE_WITH_PILOT': ('turboprop', 'thin_parts'),
    'Diamond_Visions_Scissors_Red': ('scissors', 'thin_parts'),
    'Cole_Hardware_Hammer_Black': ('hammer', 'thin_parts'),
    'Nintendo_Yoshi_Action_Figure': ('yoshi', 'hidden_back'),
    'Teenage_Mutant_Ninja_Turtles_Rahzar_Action_Figure': ('rahzar', 'hidden_back'),
    'Transformers_Age_of_Extinction_Stomp_and_Chomp_Grimlock_Figure': ('grimlock', 'hidden_back'),
    'Transformers_Age_of_Extinction_Mega_1Step_Bumblebee_Figure': ('bumblebee', 'hidden_back'),
    'Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure': ('rocket', 'hidden_back'),
    'Android_Figure_Panda': ('android', 'hidden_back'),
    'MINI_EXCAVATOR': ('excavator', 'hidden_back'),
    'SCHOOL_BUS': ('school_bus', 'hidden_back'),
    'CHICKEN_RACER': ('chicken_racer', 'hidden_back'),
    'Elephant': ('elephant', 'hidden_back'),
    'Dog': ('dog', 'hidden_back'),
    'Racoon': ('racoon', 'hidden_back'),
    'TERREX_FAST_R': ('terrex', 'hidden_back'),
    'Threshold_Porcelain_Teapot_White': ('teapot', 'symmetric'),
    'Room_Essentials_Bowl_Turquiose': ('bowl2', 'symmetric'),
}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'list'
    new_list = os.path.join(HERE, 'configs', 'objects_new.json')
    if mode == 'list':  # step 1: list for downloading (azimuth filled in later)
        objs = [{'name': n, 'short': s, 'category': c} for n, (s, c) in NEW.items()]
        json.dump({'objects': objs}, open(new_list, 'w'), indent=1)
        print('wrote', new_list, len(objs))
        return
    # step 2: choose azimuths and write the merged config
    from pilot.common import GSO_DIR
    from pilot.meshio import load_gso, normalize_unit_box
    from pilot.render import Renderer, make_camera
    r = Renderer()
    old = json.load(open(os.path.join(FC, 'configs', 'objects.json')))['objects']
    for o in old:
        o['source'] = 'pilot'
    new = []
    for o in json.load(open(new_list))['objects']:
        d = os.path.join(GSO_DIR, o['name'])
        if not os.path.exists(os.path.join(d, 'meshes', 'model.obj')):
            print('missing (download failed?)', o['name']); continue
        m = load_gso(d)
        m = m.transformed(normalize_unit_box(m.verts))
        areas = [r.render(m, make_camera(az, 20.0, res=128))[1].mean() for az in range(0, 360, 15)]
        az_star = 15 * int(np.argmax(areas))
        o['input_azimuth_deg'] = (az_star + 30) % 360
        o['source'] = 'ranker_extension'
        new.append(o)
        print(o['short'], 'max-area az', az_star, '-> input az', o['input_azimuth_deg'])
    json.dump({'_comment': 'pilot objects (azimuth by eye) + ranker extension (azimuth = argmax-area + 30 deg)',
               'objects': old + new}, open(os.path.join(HERE, 'configs', 'objects_all.json'), 'w'), indent=1)
    json.dump({'objects': new}, open(new_list, 'w'), indent=1)
    print('total objects', len(old) + len(new))


if __name__ == '__main__':
    main()
