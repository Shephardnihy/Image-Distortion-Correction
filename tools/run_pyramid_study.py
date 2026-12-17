from eual4_joint import run

if __name__ == '__main__':
    for morphology in [False, True]:
        for study in ['pyramid','timed_single']:
            run(True, True, True, morphology, study)
