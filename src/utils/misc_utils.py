from pathlib import Path
import yaml
import re

def load_yaml(path,vars:dict={}):
    path = Path(path)

    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
        #TODO Testing handling for dynamic YAML loading to reduce number of config files
        edit_yaml(config, vars)
        return config

def edit_yaml(config:dict, vars:dict):
    insertion = vars.get("insertions", {})
    for key,value in insertion.items():
        config[key] = value
    substrings = vars.get("substrings", {})
    for key,value in substrings.items():
        substring(config,key,value)


def substring(datastruct,key,value):
    #TODO add support for lists
    for val in datastruct:
        #If it's a string, replace part of the text
        if isinstance(datastruct[val], str):
            datastruct[val] = re.sub("{"+key+"}",value,datastruct[val])

        #If it's a path
        if isinstance(datastruct[val], Path):
            datastruct[val] = Path(re.sub("{"+key+"}",value,str(datastruct[val])))
        #If it's a datastruct 
        elif isinstance(datastruct[val], dict):
            substring(datastruct[val],key,value)

def make_subconfigs(path: Path):
    subconfigs_cfg = load_yaml(path)
    parent = path.parent
    #inits empty dict for simplifying logic in for loops
    compiled = [{}]
    for subconfig in subconfigs_cfg:
        #Create list for holding all 
        subcompiled = []
        newCompile = []
        #iterate over filepaths for specific config components
        for component_path in subconfigs_cfg[subconfig]:
            outYaml = load_yaml(parent / component_path)
            subcompiled.append(outYaml)
        #Iterate over subcomp and comp to be able to do a multiplicative approach(for example, 5 folds and 4 classes produces 20 total configs)
        for subcomp in subcompiled:
            for comp in compiled:
                substrings = subcomp.get("substrings",{}) | comp.get("substrings",{})
                insertions = subcomp.get("insertions",{}) | comp.get("insertions",{})
                newdict = {"substrings":substrings,"insertions":insertions}
                newCompile.append(newdict)
        compiled = newCompile
    return compiled
    
