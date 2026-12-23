; Inno Setup installer script for Vexel (Windows x64)
; Compiles dist\Vexel\ (PyInstaller onedir) into dist\release\Vexel-<version>-windows-x64-setup.exe
;
; Designed for lab / university / fab PCs:
;   - PrivilegesRequired=lowest installs into %LOCALAPPDATA%\Vexel without needing admin rights
;   - Optional task adds the install folder to the user's PATH so `vexel-cli` works in PowerShell

#ifndef MyAppVersion
  #define MyAppVersion "0.8.0b5"
#endif

[Setup]
AppId={{7F9E1D4B-2E5A-4E2F-9C7C-63E4B5A7A102}
AppName=Vexel
AppVersion={#MyAppVersion}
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

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
; Include Simplified Chinese when available in Inno Setup's Languages folder
#ifexist "compiler:Languages\ChineseSimplified.isl"
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "addtopath"; Description: "Add Vexel CLI (vexel-cli) to user PATH"; GroupDescription: "Command Line"

[Files]
Source: "..\dist\Vexel\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Vexel"; Filename: "{app}\Vexel.exe"
Name: "{group}\{cm:UninstallProgram,Vexel}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Vexel"; Filename: "{app}\Vexel.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Tasks: addtopath; Check: NeedsAddPath(ExpandConstant('{app}'))

[Run]
Filename: "{app}\Vexel.exe"; Description: "{cm:LaunchProgram,Vexel}"; Flags: nowait postinstall skipifsilent

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + Uppercase(Param) + ';', ';' + Uppercase(OrigPath) + ';') = 0;
end;
