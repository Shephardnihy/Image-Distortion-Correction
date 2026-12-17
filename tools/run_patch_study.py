from eual4_joint import run

if __name__ == '__main__':
    for morphology in [True, False]:
        for study in (['patch_validation','pixel_validation'] if morphology else ['patch_validation']):
            print(morphology,study,flush=True)
            run(False,True,True,morphology,study)
    for morphology in [True,False]:
        print(morphology,'patch_full',flush=True)
        run(True,True,True,morphology,'patch_full')
