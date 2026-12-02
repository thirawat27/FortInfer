; FortInfer — Windows installer (Inno Setup 6).
;
; Built by CI on v* tags:
;   iscc /DAppVersion=0.1.0 /DSourceExe=C:\path\to\fortinfer.exe /OC:\path\to\dist installer\fortinfer.iss
; Locally, after ./build.ps1:
;   iscc installer\fortinfer.iss        -> installer\Output\fortinfer-setup-x86_64.exe
;
; Installs fortinfer.exe into Program Files (or the user's AppData when run
; without admin rights) and adds that folder to PATH; the uninstaller removes it.

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef SourceExe
  #define SourceExe "..\build\release\fortinfer.exe"
#endif

[Setup]
AppId={{6B0F6E1C-5C1B-4F43-9C3E-0F2A7E6F4B21}
AppName=FortInfer
AppVersion={#AppVersion}
AppPublisher=FortInfer contributors
AppPublisherURL=https://github.com/thirawat27/FortInfer
AppSupportURL=https://github.com/thirawat27/FortInfer/issues
DefaultDirName={autopf}\FortInfer
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesEnvironment=yes
OutputBaseFilename=fortinfer-setup-x86_64
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\fortinfer.exe
LicenseFile=..\LICENSE

[Files]
Source: "{#SourceExe}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion isreadme
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion

[Tasks]
Name: addtopath; Description: "Add FortInfer to PATH"; GroupDescription: "Command line:"

[Code]
const
  UserEnvKey = 'Environment';
  SystemEnvKey = 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';

function EnvRoot: Integer;
begin
  if IsAdminInstallMode then Result := HKEY_LOCAL_MACHINE else Result := HKEY_CURRENT_USER;
end;

function EnvKey: String;
begin
  if IsAdminInstallMode then Result := SystemEnvKey else Result := UserEnvKey;
end;

{ ';' + Path + ';' contains ';' + Dir + ';' (case-insensitive) }
function PathHasDir(const Path, Dir: String): Boolean;
begin
  Result := Pos(';' + Uppercase(Dir) + ';', ';' + Uppercase(Path) + ';') > 0;
end;

procedure AddToPath(const Dir: String);
var
  Path: String;
begin
  if not RegQueryStringValue(EnvRoot, EnvKey, 'Path', Path) then Path := '';
  if PathHasDir(Path, Dir) then exit;
  if (Path <> '') and (Copy(Path, Length(Path), 1) <> ';') then Path := Path + ';';
  RegWriteExpandStringValue(EnvRoot, EnvKey, 'Path', Path + Dir);
end;

procedure RemoveFromPath(const Dir: String);
var
  Path, Padded: String;
  P: Integer;
begin
  if not RegQueryStringValue(EnvRoot, EnvKey, 'Path', Path) then exit;
  Padded := ';' + Path + ';';
  P := Pos(';' + Uppercase(Dir) + ';', Uppercase(Padded));
  if P = 0 then exit;
  Delete(Padded, P, Length(Dir) + 1);
  { strip the padding again }
  Path := Copy(Padded, 2, Length(Padded) - 2);
  RegWriteExpandStringValue(EnvRoot, EnvKey, 'Path', Path);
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
