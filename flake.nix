{
  description = "olive-oil: local semantic merge-check classifier service and scheduled learning pipeline";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    {
      self,
      nixpkgs,
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (
        pkgs:
        let
          pythonEnv = pkgs.python3.withPackages (
            ps: with ps; [
              fastapi
              httpx
              mypy
              pydantic
              pytest
              setuptools
              uvicorn
            ]
          );
          oliveOilWrapper = pkgs.writeShellScriptBin "olive-oil" ''
            exec ${pythonEnv}/bin/python -m olive_oil "$@"
          '';
        in
        {
          default = pkgs.mkShell {
            packages = [
              pythonEnv
              oliveOilWrapper
              pkgs.ruff
              pkgs.uv
            ];
            shellHook = ''
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
            '';
          };
        }
      );
    };
}
