; Inno Setup installer script for Vexel (Windows x64)
; Compiles dist\Vexel\ (PyInstaller onedir) into dist\release\Vexel-<version>-windows-x64-setup.exe
;
; Designed for lab / university / fab PCs:
;   - PrivilegesRequired=lowest: by default installs for the current user only, into
;     %LOCALAPPDATA%\Programs\Vexel, without admin rights. The first page lets an administrator
;     install for all users instead (C:\Program Files\Vexel).
;   - Optional task adds the install folder to PATH (the user's, or the system's for an
;     all-users install) so `vexel-cli` works in PowerShell; uninstalling removes it again.
;   - Upgrades delete the old _internal\ folder first, so no files of the previous version stay.

#ifndef MyAppVersion
  #define MyAppVersion "0.0.0"
#endif

[Setup]
AppId={{7F9E1D4B-2E5A-4E2F-9C7C-63E4B5A7A102}
AppName=Vexel
AppVersion={#MyAppVersion}
AppVerName=Vexel {#MyAppVersion}
AppPublisher=Vexel
DefaultDirName={autopf}\Vexel
DefaultGroupName=Vexel
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist\release
OutputBaseFilename=Vexel-{#MyAppVersion}-windows-x64-setup
SetupIconFile=..\src\vexel\ui\assets\vexel.ico
UninstallDisplayIcon={app}\Vexel.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesEnvironment=yes
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
; Simplified Chinese when Inno Setup ships it (unofficial translations are not installed by default)
#ifexist "compiler:Languages\ChineseSimplified.isl"
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
#endif

[CustomMessages]
english.AddToPath=Add the Vexel command line (vexel-cli) to PATH
english.CommandLine=Command line:
#ifexist "compiler:Languages\ChineseSimplified.isl"
chinesesimplified.AddToPath=把 Vexel 命令行（vexel-cli）加入 PATH
chinesesimplified.CommandLine=命令行：
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "addtopath"; Description: "{cm:AddToPath}"; GroupDescription: "{cm:CommandLine}"; Flags: unchecked

[InstallDelete]
; The previous version's runtime: PyInstaller file names change between versions.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\Vexel\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Vexel"; Filename: "{app}\Vexel.exe"
Name: "{group}\{cm:UninstallProgram,Vexel}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Vexel"; Filename: "{app}\Vexel.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Vexel.exe"; Description: "{cm:LaunchProgram,Vexel}"; Flags: nowait postinstall skipifsilent

[Code]
const
  UserEnvKey = 'Environment';
  SystemEnvKey = 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';

{ The PATH this install changes: the user's for a current-user install, the system's for all users. }
function EnvRoot: Integer;
begin
  if IsAdminInstallMode then
    Result := HKEY_LOCAL_MACHINE
  else
    Result := HKEY_CURRENT_USER;
end;

function EnvKey: string;
begin
  if IsAdminInstallMode then
    Result := SystemEnvKey
  else
    Result := UserEnvKey;
end;

function PathHas(const Paths, Dir: string): Boolean;
begin
  Result := Pos(';' + Uppercase(Dir) + ';', ';' + Uppercase(Paths) + ';') > 0;
end;

procedure AddToPath(const Dir: string);
var
  Paths: string;
begin
  if not RegQueryStringValue(EnvRoot, EnvKey, 'Path', Paths) then
    Paths := '';
  if PathHas(Paths, Dir) then
    exit;
  if (Paths <> '') and (Paths[Length(Paths)] <> ';') then
    Paths := Paths + ';';
  RegWriteExpandStringValue(EnvRoot, EnvKey, 'Path', Paths + Dir);
end;

procedure RemoveFromPath(const Dir: string);
var
  Paths, Rest, Part, Kept: string;
  P: Integer;
begin
  if not RegQueryStringValue(EnvRoot, EnvKey, 'Path', Paths) then
    exit;
  if not PathHas(Paths, Dir) then
    exit;
  Rest := Paths + ';';
  Kept := '';
  while Rest <> '' do
  begin
    P := Pos(';', Rest);
    Part := Copy(Rest, 1, P - 1);
    Delete(Rest, 1, P);
    if (Part <> '') and (CompareText(Part, Dir) <> 0) then
    begin
      if Kept <> '' then
        Kept := Kept + ';';
      Kept := Kept + Part;
    end;
  end;
  RegWriteExpandStringValue(EnvRoot, EnvKey, 'Path', Kept);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addtopath') then
    AddToPath(ExpandConstant('{app}'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    RemoveFromPath(ExpandConstant('{app}'));
end;
