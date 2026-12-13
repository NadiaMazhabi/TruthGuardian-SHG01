; Optional Inno Setup packaging step: build portable folder first on Windows.
#define AppName "Truth Guardian V10"
#define AppVer "12.0"
[Setup]
AppName={#AppName}
AppVersion={#AppVer}
DefaultDirName={localappdata}\Truth Guardian V12.0
DefaultGroupName=Truth Guardian V10
OutputDir=..\installer_output
OutputBaseFilename=TruthGuardianV12_Offline_Core_Setup
Compression=lzma
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
WizardStyle=modern
[Files]
Source: "..\dist\TruthGuardianV10\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs
[Icons]
Name: "{autoprograms}\Truth Guardian V10"; Filename: "{app}\TruthGuardianV10.exe"
[Run]
Filename: "{app}\TruthGuardianV10.exe"; Description: "Launch Truth Guardian V10"; Flags: postinstall nowait skipifsilent
