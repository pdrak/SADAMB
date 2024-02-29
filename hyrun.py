import hydra
import warnings
from omegaconf import DictConfig
from tqdm import TqdmExperimentalWarning
from rich import print

warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)


@hydra.main(config_path=".hyconf", config_name="exec.yaml", version_base=None)
def main(conf: DictConfig):
    print(
        f'Preparing to execute the following actions: {" | ".join(conf.actions.keys())}'
    )
    print("Executor starting ...")
    for action_name, action_value in conf.actions.items():
        print(f"Executing action: {action_name} ...")
        hydra.utils.instantiate(action_value)
        print(f"Execution of action: {action_name} finished.")

    print("Execution of all actions finished.")


if __name__ == "__main__":
    main()
